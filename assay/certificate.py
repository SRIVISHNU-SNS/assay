"""Certificates: building, writing, and independent verification.

A certificate is a JSON record of a curation decision. For the certified
methods it carries a one-sided guarantee about the retained pool: with
probability at least 1 - delta, the share of wrong traces among the traces
kept is at most the stated upper bound. `verify_certificate` recomputes the
whole thing from the corpus and the labels, so a reader does not have to
trust the party that produced the certificate.

What the guarantee assumes
--------------------------
The gold labels attached to audited traces are correct, and the labels were
collected on a probability sample of each stratum's accepted traces (the
sample `assay design` draws is a simple random sample without replacement).
Bounds invert the hypergeometric law of that sample exactly, so no large
stratum or asymptotic approximation is involved. The corpus, the verifier
verdicts, and the gold status of every trace are treated as fixed; the
probability is over the audit sample and the randomized rule. Labels from a
convenience sample, or labels with errors, void the guarantee.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from assay._version import __version__
from assay.audit import AuditError, labels_digest, look_digest
from assay.certify import (
    RULES,
    AuditCounts,
    audit_counts,
    choose_rule,
    plugin_scores,
    simultaneous_bounds,
)
from assay.corpus import Corpus, StratumKey, stratum_dict, stratum_label
from assay.format import pct, table
from assay.judge import JudgeScreen, screen_corpus, screening_block
from assay.recheck import (
    RecheckBounds,
    recheck_block,
    recheck_bounds,
    recheck_bounds_from_counts,
    recheck_look_counts,
    recheck_strata_block,
)
from assay.stats import hypergeom_upper, jeffreys_rate, simultaneous_alphas, weighted_mean

CERT_SCHEMA = "assay.certificate/v1"
METHODS = ("oneshot_cp", "plugin", "twostage_cp", "sequential_cp")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _corpus_block(corpus: Corpus) -> dict:
    return {
        "digest": corpus.digest,
        "n_prompts": corpus.n_prompts,
        "n_traces": corpus.n_traces,
        "n_accepted": corpus.n_accepted,
        "strata_by": (["group"] if corpus.has_group else []) + ["K", "S"],
    }


def _strata_block(
    counts: AuditCounts, upper=None, alpha=None, extra=None, screen: JudgeScreen | None = None
) -> list[dict]:
    rows = []
    for i, key in enumerate(counts.keys):
        n_i = int(counts.n[i])
        x_i = int(counts.x[i])
        row = {
            "key": stratum_dict(key),
            "stratum": stratum_label(key),
            "weight": int(round(float(counts.weights[i]))),
            "n_prompts": int(counts.n_prompts[i]),
            "n_audited": n_i,
            "n_wrong": x_i,
            "wrong_rate": (x_i / n_i) if n_i > 0 else None,
        }
        if screen is not None:
            row["n_accepted"] = int(screen.accepted_counts[i])
            row["n_flagged"] = int(screen.flagged_counts[i])
        if upper is not None:
            row["upper_bound"] = float(upper[i])
        if alpha is not None:
            row["alpha"] = float(alpha[i])
        if extra is not None:
            row.update(extra(i))
        rows.append(row)
    return rows


def keep_frame(
    corpus: Corpus, retained_keys: list[StratumKey], screen: JudgeScreen | None = None
) -> pd.DataFrame:
    """One row per accepted trace with keep = 1 for retained strata.

    With a judge screen, keep is 1 only for judge-clean traces in retained
    strata. Judge-flagged accepted traces stay in the frame with keep = 0.
    """
    keys = set(retained_keys)
    acc = corpus.accepted
    if corpus.has_group:
        trace_keys = list(zip(acc["group"], acc["K"].astype(int), acc["S"].astype(int)))
    else:
        trace_keys = [(None, int(k), int(s)) for k, s in zip(acc["K"], acc["S"])]
    if screen is None:
        keep = [1 if key in keys else 0 for key in trace_keys]
    else:
        keep = [
            1 if (key in keys and tid in screen.clean_ids) else 0
            for key, tid in zip(trace_keys, acc["trace_id"].astype(str))
        ]
    out = pd.DataFrame(
        {
            "trace_id": acc["trace_id"].astype(str).to_numpy(),
            "keep": keep,
        }
    )
    return out.sort_values("trace_id").reset_index(drop=True)


def keep_digest(kept_ids) -> str:
    """SHA-256 over the sorted retained trace ids, one per line."""
    h = hashlib.sha256()
    for tid in sorted(str(x) for x in kept_ids):
        h.update((tid + "\n").encode("utf-8"))
    return "sha256:" + h.hexdigest()


def _keep_and_digest(
    corpus: Corpus, retained_keys: list[StratumKey], screen: JudgeScreen | None = None
) -> tuple[pd.DataFrame, str]:
    keep = keep_frame(corpus, retained_keys, screen=screen)
    kept = keep.loc[keep["keep"] == 1, "trace_id"]
    return keep, keep_digest(kept)


def _empty_decision() -> dict:
    return {
        "rule": None,
        "retained_strata": [],
        "retained_names": [],
        "n_retained": 0,
        "fraction_retained": 0.0,
        "estimated_risk": None,
        "risk_upper_bound": None,
        "keep_digest": None,
    }


def _decision_block(counts, choice, est_scores, bound, *, keep_digest_value) -> dict:
    if choice["chosen"] is None:
        return _empty_decision()
    mask = choice["mask"]
    retained = [counts.keys[i] for i in np.flatnonzero(mask)]
    weight = float(counts.weights[mask].sum())
    total = (
        counts.total_weight
        if counts.total_weight is not None
        else float(counts.weights.sum())
    )
    estimated = weighted_mean(est_scores[mask], counts.weights[mask])
    return {
        "rule": choice["rule"],
        "retained_strata": [stratum_dict(k) for k in retained],
        "retained_names": [stratum_label(k) for k in retained],
        "n_retained": int(round(weight)),
        "fraction_retained": (weight / total) if total > 0 else 0.0,
        "estimated_risk": float(estimated),
        "risk_upper_bound": None if bound is None else float(bound),
        "keep_digest": keep_digest_value,
    }


def _labels_block(labels: pd.DataFrame) -> dict:
    return {"labels_digest": labels_digest(labels), "n_labels": int(len(labels))}


def _check_budget_delta(budget: float, delta: float) -> None:
    if not 0.0 < budget < 1.0:
        raise ValueError(f"budget must lie in (0, 1), got {budget}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")


def _check_recheck_share(recheck_share: float) -> float:
    if not np.isfinite(recheck_share) or not 0.0 < float(recheck_share) < 1.0:
        raise ValueError(f"recheck_share must lie in (0, 1), got {recheck_share}")
    return float(recheck_share)


def _recheck_strata_extra(bounds: RecheckBounds, i: int) -> dict:
    return {
        "n_rechecked": int(bounds.n_rechecked[i]),
        "n_mismatches": int(bounds.n_mismatches[i]),
        "max_mislabels": int(bounds.max_mislabels[i]),
        "n_wrong_adjusted": int(bounds.x_adjusted[i]),
        "alpha_recheck": float(bounds.recheck_alpha[i]),
        "upper_bound_before": float(bounds.base_upper[i]),
    }


def _recheck_warnings(bounds: RecheckBounds, counts: AuditCounts) -> list[str]:
    warnings: list[str] = []
    unrechecked = [
        stratum_label(counts.keys[i])
        for i in range(counts.m)
        if counts.n[i] > 0 and bounds.n_rechecked[i] == 0
    ]
    if unrechecked:
        warnings.append(
            "No recheck labels in: " + ", ".join(unrechecked) + ". Audit label errors there "
            "are not bounded, so those strata receive upper bound 1.0."
        )
    if bounds.total_mismatches:
        warnings.append(
            f"Recheck found {bounds.total_mismatches:,} label disagreement(s) among "
            f"{bounds.total_rechecked:,} rechecked labels; bounds were widened for mislabeled "
            "audit labels."
        )
    return warnings


def run_oneshot(
    corpus: Corpus,
    labels: pd.DataFrame,
    *,
    budget: float,
    delta: float,
    rule: str = "threshold",
    simultaneous: str = "bonferroni",
    method: str = "certified",
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
    recheck_labels: pd.DataFrame | None = None,
    recheck_share: float = 0.5,
) -> RunResult:
    """One audit, then either a certified rule or a plugin rule.

    certified: simultaneous one-sided exact bounds at level delta over every
        stratum (each inverting the hypergeometric law of the stratum's
        simple random sample), then the largest rule candidate whose weighted
        upper bound fits the budget.
    plugin: the same rule selection on Jeffreys point estimates, with no
        guarantee.
    judge_labels: optional judge labels table or `JudgeScreen`. Only
        judge-clean accepted traces enter the pool, stratum weights become the
        judge-clean counts, and the guarantee covers the retained judge-clean
        pool.
    recheck_labels: optional resolved labels from a fresh SRSWOR recheck of
        some audited traces. Only supported for method="certified". Each
        stratum's wrong count is widened by the exact finite-population upper
        bound on how many audit labels in that stratum could be wrong, and
        `recheck_share` of delta is spent on those label-error bounds.
    """
    if method not in ("certified", "plugin"):
        raise ValueError("method must be 'certified' or 'plugin'")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    _check_budget_delta(budget, delta)
    if recheck_labels is not None:
        if method != "certified":
            raise ValueError("recheck_labels is only supported with method='certified'")
        recheck_share = _check_recheck_share(recheck_share)

    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None
    counts = audit_counts(corpus, labels, screen=screen)
    estimates = plugin_scores(counts)
    warnings: list[str] = []

    if method == "certified":
        recheck: RecheckBounds | None = None
        if recheck_labels is None:
            upper, alpha = simultaneous_bounds(counts, delta, simultaneous)
        else:
            recheck = recheck_bounds(
                corpus,
                counts,
                labels,
                recheck_labels,
                delta=delta,
                simultaneous=simultaneous,
                share=recheck_share,
            )
            upper = recheck.upper
            alpha = recheck.audit_alpha
        choice = choose_rule(counts, upper, budget, rule)
        if recheck is None:
            strata = _strata_block(counts, upper=upper, alpha=alpha, screen=screen)
        else:
            strata = _strata_block(
                counts,
                upper=upper,
                alpha=alpha,
                extra=lambda i: _recheck_strata_extra(recheck, i),
                screen=screen,
            )
        warnings.extend(_warnings_for_audit(counts, choice, method="certified", screen=screen))
        if recheck is not None:
            warnings.extend(_recheck_warnings(recheck, counts))
        guarantee = None
        if choice["chosen"] is None:
            bound = None
            certified = False
            keep, keep_hash = None, None
        else:
            bound = float(choice["risk_score"])
            certified = bool(bound <= budget + 1e-12)
            kept_keys = [counts.keys[i] for i in np.flatnonzero(choice["mask"])]
            keep, keep_hash = _keep_and_digest(corpus, kept_keys, screen=screen)
            if certified:
                if recheck is None:
                    if screen is None:
                        scope = "realized retained pool, given this corpus and the audit labels"
                        statement = (
                            f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                            f"retained traces are wrong (the budget was {pct(budget, 2)}). The guarantee "
                            "covers the pool actually kept from this corpus. It rests on two assumptions: "
                            "the audit labels are correct gold labels, and they were collected on a "
                            "probability sample of each stratum (as `assay design` draws) independently of "
                            "the verifier's verdict."
                        )
                    else:
                        scope = (
                            "realized retained judge-clean pool, given this corpus, the judge labels, "
                            "and the audit labels"
                        )
                        statement = (
                            f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                            f"retained judge-clean traces are wrong (the budget was {pct(budget, 2)}). "
                            f"The judge labels (digest {screen.digest}) were fixed before the audit "
                            "sample was drawn, and only accepted traces the judge labeled 1 entered the "
                            "sampled pool. The guarantee covers the pool actually kept from this corpus. "
                            "It rests on two assumptions: the audit labels are correct gold labels, and "
                            "they were collected on a probability sample of the judge-clean traces in "
                            "each stratum (as `assay design` draws) independently of the verifier's "
                            "verdict and the judge's label. No assumption is made about the judge's "
                            "accuracy: missed errors remain for the audit to find, and correctly flagged "
                            "traces are only left out of the retained pool."
                        )
                else:
                    n_re_total = recheck.total_rechecked
                    n_mis_total = recheck.total_mismatches
                    audit_share_text = pct(1.0 - recheck_share, 0)
                    recheck_share_text = pct(recheck_share, 0)
                    if screen is None:
                        scope = (
                            "realized retained pool, given this corpus, the audit labels, and the "
                            "recheck labels"
                        )
                        statement = (
                            f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                            f"retained traces are wrong (the budget was {pct(budget, 2)}). Label errors "
                            f"were bounded by rechecking {n_re_total:,} of {int(counts.n_labels):,} audit "
                            f"labels ({n_mis_total:,} disagreement(s)), drawn as a simple random sample "
                            "without replacement within each stratum and independently of the audit "
                            f"labels. The risk level delta was split between audit-sampling bounds "
                            f"({audit_share_text} of delta) and label-error bounds ({recheck_share_text} "
                            "of delta), combined by a union bound over both sides and strata. The guarantee "
                            "covers the pool actually kept from this corpus. It rests on three assumptions: the "
                            "recheck labels are correct gold labels, the audit labels were collected on "
                            "a probability sample of each stratum (as `assay design` draws), and the "
                            "recheck sample was drawn independently of the audit labels."
                        )
                    else:
                        scope = (
                            "realized retained judge-clean pool, given this corpus, the judge labels, "
                            "the audit labels, and the recheck labels"
                        )
                        statement = (
                            f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                            f"retained judge-clean traces are wrong (the budget was {pct(budget, 2)}). "
                            f"The judge labels (digest {screen.digest}) were fixed before the audit "
                            "sample was drawn, and only accepted traces the judge labeled 1 entered the "
                            f"sampled pool. Label errors were bounded by rechecking {n_re_total:,} of "
                            f"{int(counts.n_labels):,} audit labels ({n_mis_total:,} disagreement(s)), "
                            "drawn as a simple random sample without replacement within each stratum "
                            "and independently of the audit labels. The risk level delta was split "
                            f"between audit-sampling bounds ({audit_share_text} of delta) and "
                            f"label-error bounds ({recheck_share_text} of delta), combined by a union "
                            "bound over both sides and strata. The guarantee covers the pool actually kept "
                            "from this corpus. It rests on three assumptions: the recheck labels are correct gold "
                            "labels, the audit labels were collected on a probability sample of the "
                            "judge-clean traces in each stratum (as `assay design` draws), and the "
                            "recheck sample was drawn independently of the audit labels. No assumption "
                            "is made about the judge's accuracy."
                        )
                guarantee = {
                    "confidence": 1.0 - delta,
                    "budget": budget,
                    "risk_bound": bound,
                    "scope": scope,
                    "statement": statement,
                }
        decision = _decision_block(counts, choice, estimates, bound, keep_digest_value=keep_hash)
        cert_method = "oneshot_cp"
        parameters = {
            "budget": budget,
            "delta": delta,
            "rule": rule,
            "simultaneous": simultaneous,
        }
        if recheck is not None:
            parameters["recheck_share"] = recheck_share
        pilot_block = None
        recheck_cert = (
            recheck_block(
                recheck,
                counts,
                recheck_labels,
                delta=delta,
                share=recheck_share,
            )
            if recheck is not None and recheck_labels is not None
            else None
        )
    else:
        choice = choose_rule(counts, estimates, budget, rule)
        strata = _strata_block(counts, screen=screen)
        warnings.extend(_warnings_for_audit(counts, choice, method="plugin", screen=screen))
        if choice["chosen"] is None:
            keep, keep_hash = None, None
        else:
            kept_keys = [counts.keys[i] for i in np.flatnonzero(choice["mask"])]
            keep, keep_hash = _keep_and_digest(corpus, kept_keys, screen=screen)
        decision = _decision_block(counts, choice, estimates, None, keep_digest_value=keep_hash)
        certified = None
        guarantee = None
        cert_method = "plugin"
        parameters = {"budget": budget, "delta": delta, "rule": rule, "simultaneous": None}
        pilot_block = None
        recheck_cert = None

    cert = {
        "schema": CERT_SCHEMA,
        "assay_version": __version__,
        "created_at": _now(),
        "method": cert_method,
        "certified": certified,
        "corpus": _corpus_block(corpus),
        "parameters": parameters,
        "audit": _labels_block(labels),
    }
    if screen is not None:
        cert["screening"] = screening_block(screen)
    if recheck_cert is not None:
        cert["recheck"] = recheck_cert
    cert.update(
        {
            "strata": strata,
            "pilot": pilot_block,
            "decision": decision,
            "guarantee": guarantee,
            "warnings": warnings,
        }
    )
    return RunResult(certificate=cert, keep=keep, counts=counts, choice=choice)


def _warnings_for_audit(
    counts: AuditCounts, choice: dict, method: str, screen: JudgeScreen | None = None
) -> list[str]:
    warnings = []
    eligible = counts.weights > 0
    if screen is not None and not eligible.any():
        warnings.append(
            "The judge flagged every accepted trace, so there is no judge-clean pool to audit or retain."
        )
        if method == "plugin":
            warnings.append(
                "Plugin selection uses point estimates only. The probability that the true risk of the "
                "retained pool exceeds the budget is not controlled."
            )
        return warnings
    unlabelled = int(((counts.n == 0) & eligible).sum())
    if unlabelled:
        warnings.append(
            f"{unlabelled} of {int(eligible.sum())} strata received no audit labels. Their upper bound is 1.0, "
            "so they are not retained unless their share of the corpus is below the budget."
        )
    thin = [
        stratum_label(counts.keys[i])
        for i in range(counts.m)
        if eligible[i] and 0 < counts.n[i] < 10
    ]
    if thin:
        warnings.append("Fewer than 10 labels in: " + ", ".join(thin) + ". Bounds there will be wide.")
    if choice["retained_weight"] == 0:
        warnings.append(
            "No candidate rule met the budget. Nothing is retained; audit more traces or raise the budget."
        )
    if method == "plugin":
        warnings.append(
            "Plugin selection uses point estimates only. The probability that the true risk of the "
            "retained pool exceeds the budget is not controlled."
        )
    return warnings


def _parse_looks(labels: pd.DataFrame, looks: int) -> np.ndarray:
    """Validate the look column of sequential labels and return integers."""
    if "look" not in labels.columns:
        raise ValueError(
            "sequential labels need a look column; draw the design with looks=... "
            "or `assay design --looks`"
        )
    raw = pd.to_numeric(labels["look"], errors="coerce")
    array = raw.to_numpy(dtype=float)
    valid = np.isfinite(array) & (array == np.floor(array)) & (array >= 1) & (array <= looks)
    if not bool(valid.all()):
        bad = labels.loc[~valid, "look"].drop_duplicates().tolist()[:5]
        raise ValueError(
            f"look values must be whole numbers from 1 to {looks}; found {bad!r}"
        )
    return array.astype(int)


def run_sequential(
    corpus: Corpus,
    labels: pd.DataFrame,
    *,
    looks: int,
    budget: float,
    delta: float,
    rule: str = "threshold",
    simultaneous: str = "bonferroni",
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
    recheck_labels: pd.DataFrame | None = None,
    recheck_share: float = 0.5,
) -> RunResult:
    """Group-sequential certified audit with pre-registered looks.

    The audit has `looks` pre-registered looks. Labels carry a `look` column
    from 1 to `looks`, produced by a nested design: within each stratum the
    traces with look <= k are a simple random sample without replacement for
    every k. At look k the cumulative labels (look <= k) are used to compute
    simultaneous exact bounds over strata, each at level delta / looks, so by
    a union bound over all looks and strata the bounds hold simultaneously
    with probability at least 1 - delta. The procedure stops at the first
    look whose chosen rule fits the budget; if no look does, nothing is
    certified. Reporting the first certifying look (instead of peeking
    freely) is what keeps the guarantee exact while saving labels when the
    audit is already clean early.

    With `recheck_labels`, each rechecked audit label is matched back to its
    original audit look; at look k the recheck sample restricted to look <= k
    is a simple random sample without replacement of the cumulative audit
    labels. `recheck_share` of delta is spent equally across looks on
    label-error bounds and the rest equally across looks on audit bounds, so
    a union bound over both sides, strata, and looks still gives 1 - delta.
    """
    if isinstance(looks, bool) or not isinstance(looks, (int, np.integer)):
        raise ValueError("looks must be a whole number")
    looks = int(looks)
    if looks < 1:
        raise ValueError("looks must be positive")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    _check_budget_delta(budget, delta)
    if recheck_labels is not None:
        recheck_share = _check_recheck_share(recheck_share)

    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None
    look_array = _parse_looks(labels, looks)
    alpha_per_look = delta / looks
    recheck_counts = None
    audit_alpha_side = None
    recheck_alpha_side = None
    if recheck_labels is not None:
        recheck_counts = recheck_look_counts(
            corpus, labels, recheck_labels, looks=looks, look_array=look_array
        )
        m = len(corpus.keys)
        audit_alpha_side = simultaneous_alphas(
            m, alpha_per_look * (1.0 - recheck_share), simultaneous
        )
        recheck_alpha_side = simultaneous_alphas(
            m, alpha_per_look * recheck_share, simultaneous
        )
        assert audit_alpha_side is not None and recheck_alpha_side is not None
    history: list[dict] = []
    stopping = None
    final_counts = None
    final_choice = None
    final_upper = None
    final_alpha = None
    final_estimates = None
    final_recheck = None

    for k in range(1, looks + 1):
        cumulative = labels.loc[look_array <= k].reset_index(drop=True)
        if len(cumulative) == 0:
            raise ValueError(f"no labels have look <= {k}; look 1 needs at least one label")
        counts = audit_counts(corpus, cumulative, screen=screen)
        estimates = plugin_scores(counts)
        if recheck_counts is None:
            upper, alpha = simultaneous_bounds(counts, alpha_per_look, simultaneous)
            look_recheck = None
        else:
            look_recheck = recheck_bounds_from_counts(
                counts,
                recheck_counts.n_rechecked[k - 1],
                recheck_counts.n_mismatches[k - 1],
                audit_alpha=audit_alpha_side,
                recheck_alpha=recheck_alpha_side,
            )
            upper = look_recheck.upper
            alpha = look_recheck.audit_alpha
        choice = choose_rule(counts, upper, budget, rule)
        feasible = choice["chosen"] is not None
        bound = float(choice["risk_score"]) if feasible else None
        is_certified = bool(feasible and bound <= budget + 1e-12)
        decision = _decision_block(counts, choice, estimates, bound, keep_digest_value=None)
        entry = {
            "look": k,
            "new_labels": int((look_array == k).sum()),
            "n_labels": int(counts.n_labels),
            "n_wrong": int(counts.n_wrong),
            "decision": decision,
            "certified": is_certified,
            "stopped": is_certified,
        }
        if look_recheck is not None:
            entry["n_rechecked"] = int(look_recheck.total_rechecked)
            entry["n_mismatches"] = int(look_recheck.total_mismatches)
            entry["recheck_strata"] = recheck_strata_block(look_recheck, counts)
        history.append(entry)
        final_counts, final_choice, final_upper, final_alpha, final_estimates = (
            counts,
            choice,
            upper,
            alpha,
            estimates,
        )
        final_recheck = look_recheck
        if is_certified:
            stopping = k
            break

    assert final_counts is not None and final_choice is not None
    assert final_upper is not None and final_alpha is not None and final_estimates is not None
    warnings: list[str] = []
    warnings.extend(_warnings_for_audit(final_counts, final_choice, method="certified", screen=screen))
    if final_recheck is not None:
        warnings.extend(_recheck_warnings(final_recheck, final_counts))
    decision = history[-1]["decision"]
    if stopping is not None:
        certified = True
        kept_keys = [final_counts.keys[i] for i in np.flatnonzero(final_choice["mask"])]
        keep, keep_hash = _keep_and_digest(corpus, kept_keys, screen=screen)
        decision["keep_digest"] = keep_hash
        history[-1]["decision"]["keep_digest"] = keep_hash
        bound = float(decision["risk_upper_bound"])
        if stopping < looks:
            warnings.append(
                f"The audit stopped at look {stopping} of {looks}; labels in later looks were not used."
            )
            if (
                recheck_counts is not None
                and final_recheck is not None
                and recheck_counts.total_rechecked > final_recheck.total_rechecked
            ):
                warnings.append("Recheck labels for later looks were not used.")
        if final_recheck is None:
            if screen is None:
                scope = "realized retained pool, given this corpus and the sequential audit labels"
                statement = (
                    f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                    f"retained traces are wrong (the budget was {pct(budget, 2)}). The audit had "
                    f"{looks} pre-registered look(s) with equal alpha spending (delta/{looks} per look) "
                    f"and stopped at look {stopping}, the first look whose chosen set met the budget. "
                    "The guarantee covers the pool actually kept from this corpus. It rests on two "
                    "assumptions: the audit labels are correct gold labels, and they were collected on "
                    "a probability sample of each stratum (as `assay design` draws) nested across looks."
                )
            else:
                scope = (
                    "realized retained judge-clean pool, given this corpus, the judge labels, and the "
                    "sequential audit labels"
                )
                statement = (
                    f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                    f"retained judge-clean traces are wrong (the budget was {pct(budget, 2)}). The "
                    f"judge labels (digest {screen.digest}) were fixed before the audit sample was "
                    f"drawn. The audit had {looks} pre-registered look(s) with equal alpha spending "
                    f"(delta/{looks} per look) and stopped at look {stopping}, the first look whose "
                    "chosen set met the budget. The guarantee covers the pool actually kept from this "
                    "corpus. It rests on two assumptions: the audit labels are correct gold labels, "
                    "and they were collected on a probability sample of the judge-clean traces in each "
                    "stratum nested across looks; no assumption is made about the judge's accuracy."
                )
        else:
            n_re_total = final_recheck.total_rechecked
            n_mis_total = final_recheck.total_mismatches
            audit_share_text = pct(1.0 - recheck_share, 0)
            recheck_share_text = pct(recheck_share, 0)
            if screen is None:
                scope = (
                    "realized retained pool, given this corpus, the sequential audit labels, and "
                    "the recheck labels"
                )
                statement = (
                    f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                    f"retained traces are wrong (the budget was {pct(budget, 2)}). The audit had "
                    f"{looks} pre-registered look(s) with equal alpha spending (delta/{looks} per look) "
                    f"and stopped at look {stopping}, the first look whose chosen set met the budget. "
                    f"Label errors were bounded by rechecking {n_re_total:,} of "
                    f"{int(final_counts.n_labels):,} audit labels ({n_mis_total:,} disagreement(s)), "
                    "drawn as a simple random sample without replacement within each stratum and "
                    "independently of the audit labels. The risk level delta was split between "
                    f"audit-sampling bounds ({audit_share_text} of delta) and label-error bounds "
                    f"({recheck_share_text} of delta), each spent equally across the {looks} look(s) "
                    "and combined by a union bound over both sides, strata, and looks. The guarantee "
                    "covers the pool actually kept from this corpus. It rests on three assumptions: "
                    "the recheck labels are correct gold labels, the audit labels were collected on "
                    "a probability sample of each stratum (as `assay design` draws) nested across "
                    "looks, and the recheck sample was drawn independently of the audit labels."
                )
            else:
                scope = (
                    "realized retained judge-clean pool, given this corpus, the judge labels, the "
                    "sequential audit labels, and the recheck labels"
                )
                statement = (
                    f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                    f"retained judge-clean traces are wrong (the budget was {pct(budget, 2)}). The "
                    f"judge labels (digest {screen.digest}) were fixed before the audit sample was "
                    f"drawn. The audit had {looks} pre-registered look(s) with equal alpha spending "
                    f"(delta/{looks} per look) and stopped at look {stopping}, the first look whose "
                    "chosen set met the budget. "
                    f"Label errors were bounded by rechecking {n_re_total:,} of "
                    f"{int(final_counts.n_labels):,} audit labels ({n_mis_total:,} disagreement(s)), "
                    "drawn as a simple random sample without replacement within each stratum and "
                    "independently of the audit labels. The risk level delta was split between "
                    f"audit-sampling bounds ({audit_share_text} of delta) and label-error bounds "
                    f"({recheck_share_text} of delta), each spent equally across the {looks} look(s) "
                    "and combined by a union bound over both sides, strata, and looks. The guarantee "
                    "covers the pool actually kept from this corpus. It rests on three assumptions: "
                    "the recheck labels are correct gold labels, the audit labels were collected on "
                    "a probability sample of the judge-clean traces in each stratum (as `assay "
                    "design` draws) nested across looks, and the recheck sample was drawn "
                    "independently of the audit labels. No assumption is made about the judge's "
                    "accuracy."
                )
        guarantee = {
            "confidence": 1.0 - delta,
            "budget": budget,
            "risk_bound": bound,
            "scope": scope,
            "statement": statement,
        }
    else:
        certified = False
        keep, keep_hash, guarantee = None, None, None
        decision = _decision_block(
            final_counts, final_choice, final_estimates,
            float(final_choice["risk_score"]) if final_choice["chosen"] is not None else None,
            keep_digest_value=None,
        )
        history[-1]["decision"] = dict(decision)
        warnings.append(
            f"No look certified at budget {pct(budget, 2)} after {looks} look(s). "
            "Nothing is retained; audit more traces or raise the budget."
        )

    if final_recheck is None:
        strata = _strata_block(final_counts, upper=final_upper, alpha=final_alpha, screen=screen)
    else:
        recheck_final = final_recheck
        strata = _strata_block(
            final_counts,
            upper=final_upper,
            alpha=final_alpha,
            extra=lambda i: _recheck_strata_extra(recheck_final, i),
            screen=screen,
        )
    parameters = {
        "budget": budget,
        "delta": delta,
        "rule": rule,
        "simultaneous": simultaneous,
        "looks": looks,
        "alpha_spending": "equal",
    }
    if final_recheck is not None:
        parameters["recheck_share"] = recheck_share
    cert = {
        "schema": CERT_SCHEMA,
        "assay_version": __version__,
        "created_at": _now(),
        "method": "sequential_cp",
        "certified": certified,
        "corpus": _corpus_block(corpus),
        "parameters": parameters,
        "audit": {
            "labels_digest": labels_digest(labels),
            "n_labels": int(len(labels)),
            "look_digest": look_digest(labels),
        },
    }
    if screen is not None:
        cert["screening"] = screening_block(screen)
    if final_recheck is not None and recheck_labels is not None and recheck_counts is not None:
        cert["recheck"] = recheck_block(
            final_recheck,
            final_counts,
            recheck_labels,
            delta=delta,
            share=recheck_share,
            n_mismatches=recheck_counts.total_mismatches,
        )
    cert.update(
        {
            "strata": strata,
            "sequential": {
                "n_looks": looks,
                "alpha_per_look": alpha_per_look,
                "stopping_look": stopping,
                "history": history,
            },
            "pilot": None,
            "decision": decision,
            "guarantee": guarantee,
            "warnings": warnings,
        }
    )
    return RunResult(certificate=cert, keep=keep, counts=final_counts, choice=final_choice)


def run_twostage(
    corpus: Corpus,
    pilot_labels: pd.DataFrame,
    cert_labels: pd.DataFrame,
    *,
    budget: float,
    delta: float,
    rule: str = "threshold",
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
) -> RunResult:
    """Select a rule on a pilot audit, then certify it on a fresh audit.

    The pilot audit picks the retained set G by the plugin rule. That set is
    then frozen. The certification audit contributes labels only for traces
    in the strata of G that were not in the pilot, drawn as a fresh simple
    random sample from the remaining traces of each stratum. For s in G, with
    W_s accepted traces, n_p pilot labels of which x_p were wrong, and n_c
    certification labels of which x_c were wrong, let

        H_s = hypergeom_upper(x_c, n_c, W_s - n_p, delta / |G|)

    be the exact upper limit on the wrong share of the W_s - n_p traces that
    the pilot did not cover. The stratum bound is

        U_s = (x_p + (W_s - n_p) * H_s) / W_s

    which is valid conditional on the pilot sample: the pilot labels are
    known, and the certification sample is drawn without replacement from
    the remaining traces. A union bound over the |G| strata in G, whose
    number is fixed once the pilot is conditioned on, gives the guarantee.

    With `judge_labels`, W_s is the judge-clean count C_s in each stratum,
    both audits sample only judge-clean traces, and the guarantee covers the
    retained judge-clean pool without assuming the judge is accurate.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    _check_budget_delta(budget, delta)
    overlap = set(pilot_labels["trace_id"].astype(str)) & set(cert_labels["trace_id"].astype(str))
    if overlap:
        raise ValueError(
            f"pilot and certification labels share {len(overlap)} trace ids; the certification "
            "audit must be drawn from traces that were not in the pilot"
        )

    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None
    pilot_counts = audit_counts(corpus, pilot_labels, screen=screen)
    pilot_est = plugin_scores(pilot_counts)
    pilot_choice = choose_rule(pilot_counts, pilot_est, budget, rule)
    gstar = np.flatnonzero(pilot_choice["mask"])
    k = len(gstar)

    cert_counts = audit_counts(corpus, cert_labels, screen=screen)
    weights = pilot_counts.weights
    original_total = (
        pilot_counts.total_weight
        if pilot_counts.total_weight is not None
        else float(weights.sum())
    )
    m = cert_counts.m
    warnings: list[str] = []

    in_g = set(int(i) for i in gstar)
    outside = [i for i in range(m) if cert_counts.n[i] > 0 and i not in in_g]
    if outside:
        n_out = int(cert_counts.n[outside].sum())
        warnings.append(
            f"{n_out} certification labels fall in strata outside the pilot rule and do not enter the bound."
        )

    pilot_block = {
        "labels_digest": labels_digest(pilot_labels),
        "n_labels": int(len(pilot_labels)),
        "n_pilot_wrong": int(pilot_counts.n_wrong),
        "rule": pilot_choice["rule"],
        "estimated_risk": (
            float(weighted_mean(pilot_est[gstar], weights[gstar])) if k else None
        ),
        "strata": _strata_block(
            pilot_counts,
            extra=lambda i: {"estimate": float(pilot_est[i])},
            screen=screen,
        ),
    }

    n_p = pilot_counts.n
    x_p = pilot_counts.x
    n_both = n_p + cert_counts.n
    x_both = x_p + cert_counts.x
    est_both = np.ones(m, dtype=float)
    has_any = n_both > 0
    est_both[has_any] = jeffreys_rate(x_both[has_any], n_both[has_any])

    if k == 0:
        warnings.append(
            "The pilot rule retained nothing (no candidate met the budget on the pilot audit)."
        )
        decision = _empty_decision()
        certified = False
        guarantee = None
        keep = None
        strata = _strata_block(
            cert_counts,
            extra=lambda i: {
                "in_pilot_rule": False,
                "pilot_n_audited": int(n_p[i]),
                "pilot_n_wrong": int(x_p[i]),
                "estimate": float(est_both[i]),
            },
            screen=screen,
        )
    else:
        alpha_value = delta / k
        upper = np.ones(m, dtype=float)
        for i in sorted(in_g):
            rem = float(weights[i] - n_p[i])
            n_c = int(cert_counts.n[i])
            if n_c > rem:
                raise ValueError(
                    f"{n_c} certification labels in stratum {stratum_label(pilot_counts.keys[i])!r} "
                    f"exceed the {int(rem)} traces left after the pilot"
                )
            u_rem = float(hypergeom_upper(int(cert_counts.x[i]), n_c, int(rem), alpha_value)) if n_c > 0 else 1.0
            upper[i] = (float(x_p[i]) + rem * u_rem) / float(weights[i])
        bound = float(np.sum(weights[gstar] * upper[gstar]) / np.sum(weights[gstar]))
        certified = bool(bound <= budget + 1e-12)
        if certified:
            kept_keys = [pilot_counts.keys[i] for i in gstar]
            keep, keep_hash = _keep_and_digest(corpus, kept_keys, screen=screen)
            if screen is None:
                scope = (
                    "realized retained pool, given this corpus, the pilot audit, and the "
                    "certification audit"
                )
                statement = (
                    f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                    f"retained traces are wrong (the budget was {pct(budget, 2)}). The retained set "
                    "was chosen by the pilot audit before the certification labels were drawn, and "
                    "the certification labels are correct gold labels on a fresh sample of the "
                    "traces in the retained strata that were not in the pilot."
                )
            else:
                scope = (
                    "realized retained judge-clean pool, given this corpus, the judge labels, "
                    "the pilot audit, and the certification audit"
                )
                statement = (
                    f"With probability at least {1.0 - delta:.2f}, at most {pct(bound, 2)} of the "
                    f"retained judge-clean traces are wrong (the budget was {pct(budget, 2)}). "
                    f"The judge labels (digest {screen.digest}) were fixed before the pilot audit "
                    "was drawn, so the judge-clean traces formed the fixed pool that both audits "
                    "sampled from. The retained set was chosen by the pilot audit before the "
                    "certification labels were drawn, and the certification labels are correct "
                    "gold labels on a fresh sample of the judge-clean traces in the retained "
                    "strata that were not in the pilot. No assumption is made about the judge's "
                    "accuracy: missed errors remain for the audits to find, and correctly flagged "
                    "traces are only left out of the retained pool."
                )
            guarantee = {
                "confidence": 1.0 - delta,
                "budget": budget,
                "risk_bound": bound,
                "scope": scope,
                "statement": statement,
            }
        else:
            keep, keep_hash, guarantee = None, None, None
            warnings.append(
                f"The pilot rule could not be certified: its upper bound is {pct(bound, 2)}, above the "
                f"budget of {pct(budget, 2)}. No traces are certified. Add labels to the certification "
                "audit or raise the budget."
            )
        decision = {
            "rule": pilot_choice["rule"],
            "retained_strata": [stratum_dict(pilot_counts.keys[i]) for i in gstar],
            "retained_names": [stratum_label(pilot_counts.keys[i]) for i in gstar],
            "n_retained": int(round(float(weights[gstar].sum()))),
            "fraction_retained": (
                float(weights[gstar].sum() / original_total) if original_total > 0 else 0.0
            ),
            "estimated_risk": float(weighted_mean(est_both[gstar], weights[gstar])),
            "risk_upper_bound": bound,
            "keep_digest": keep_hash,
        }
        unaudited_in_g = [stratum_label(pilot_counts.keys[i]) for i in gstar if cert_counts.n[i] == 0]
        if unaudited_in_g:
            warnings.append(
                "Strata in the pilot rule with no certification labels (the unaudited remainder "
                "gets bound 1.0): " + ", ".join(unaudited_in_g)
            )
        thin = [stratum_label(pilot_counts.keys[i]) for i in gstar if 0 < cert_counts.n[i] < 10]
        if thin:
            warnings.append("Fewer than 10 certification labels in: " + ", ".join(thin) + ".")
        strata = _strata_block(
            cert_counts,
            upper=upper,
            alpha=np.full(m, alpha_value),
            extra=lambda i: {
                "in_pilot_rule": bool(i in in_g),
                "pilot_n_audited": int(n_p[i]),
                "pilot_n_wrong": int(x_p[i]),
                "estimate": float(est_both[i]),
            },
            screen=screen,
        )

    cert = {
        "schema": CERT_SCHEMA,
        "assay_version": __version__,
        "created_at": _now(),
        "method": "twostage_cp",
        "certified": certified,
        "corpus": _corpus_block(corpus),
        "parameters": {
            "budget": budget,
            "delta": delta,
            "rule": rule,
            "simultaneous": "bonferroni_over_retained_strata",
        },
        "audit": _labels_block(cert_labels),
    }
    if screen is not None:
        cert["screening"] = screening_block(screen)
    cert.update(
        {
            "strata": strata,
            "pilot": pilot_block,
            "decision": decision,
            "guarantee": guarantee,
            "warnings": warnings,
        }
    )
    return RunResult(certificate=cert, keep=keep, counts=cert_counts, choice=pilot_choice)


@dataclass
class RunResult:
    certificate: dict
    keep: pd.DataFrame | None
    counts: AuditCounts
    choice: dict


def write_certificate(cert: dict, out_dir: str | Path, keep: pd.DataFrame | None = None) -> dict:
    """Write certificate.json, certificate.md, and keep.csv when applicable."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    cert_path = out / "certificate.json"
    cert_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    paths["certificate"] = str(cert_path)
    md_path = out / "certificate.md"
    md_path.write_text(certificate_markdown(cert), encoding="utf-8")
    paths["summary"] = str(md_path)
    keep_path = out / "keep.csv"
    if keep is not None:
        keep.to_csv(keep_path, index=False)
        paths["keep"] = str(keep_path)
    elif keep_path.exists():
        # A stale keep.csv next to a result with no retained set would be easy to misuse.
        keep_path.unlink()
    return paths


def certificate_markdown(cert: dict) -> str:
    """Human summary of a certificate."""
    method = cert["method"]
    certified = cert["certified"]
    lines: list[str] = []
    if method == "plugin":
        lines.append("# Assay selection (no risk guarantee)")
    elif certified:
        lines.append("# Assay certificate")
    else:
        lines.append("# Assay result: not certified")
    lines.append("")
    corpus = cert["corpus"]
    params = cert["parameters"]
    lines.append(
        f"- Corpus: {corpus['n_prompts']:,} prompts, {corpus['n_traces']:,} traces, "
        f"{corpus['n_accepted']:,} accepted by the verifier"
    )
    lines.append(f"- Corpus digest: `{corpus['digest']}`")
    screening = cert.get("screening")
    if screening is not None:
        lines.append(
            f"- Judge screening: {screening['n_clean']:,} of {screening['n_accepted']:,} accepted "
            f"traces marked clean (judge label 1); {screening['n_flagged']:,} flagged "
            f"({screening['n_uncertain']:,} as UNCERTAIN)"
        )
        lines.append(f"- Judge labels digest: `{screening['labels_digest']}`")
    lines.append(f"- Method: `{method}`")
    lines.append(f"- Budget: {pct(params['budget'], 2)} wrong traces in the retained pool")
    lines.append(f"- Confidence: {pct(1.0 - params['delta'], 0)} (delta = {params['delta']})")
    lines.append(f"- Rule family: {params['rule']}")
    dec = cert["decision"]
    lines.append(
        f"- Retained: {dec['n_retained']:,} accepted traces ({pct(dec['fraction_retained'])}) "
        f"from {len(dec['retained_strata'])} strata"
    )
    lines.append(f"- Estimated wrong rate in the retained pool: {pct(dec['estimated_risk'], 2)}")
    if dec["risk_upper_bound"] is not None:
        if certified:
            lines.append(
                f"- Upper bound on the wrong rate of the retained pool: {pct(dec['risk_upper_bound'], 2)}"
            )
        else:
            lines.append(
                f"- Upper bound on the wrong rate of the proposed pool: {pct(dec['risk_upper_bound'], 2)} "
                "(above the budget; not certified)"
            )
    lines.append(f"- Labels digest: `{cert['audit']['labels_digest']}`")
    recheck = cert.get("recheck")
    if recheck is not None:
        lines.append(
            f"- Recheck: {recheck['n_labels']:,} labels rechecked, "
            f"{recheck['n_mismatches']:,} disagreed with the audit labels "
            f"(digest `{recheck['labels_digest']}`)"
        )
    lines.append("")
    if cert["guarantee"] is not None:
        lines.append("## What this certifies")
        lines.append("")
        lines.append(cert["guarantee"]["statement"])
        lines.append("")
    if recheck is not None:
        lines.append("## Recheck")
        lines.append("")
        bounds_text = (
            "a union bound over both sides, strata, and looks keeps the overall confidence."
            if method == "sequential_cp"
            else "a union bound over both sides and strata keeps the overall confidence."
        )
        lines.append(
            f"{recheck['n_labels']:,} audited labels were rechecked independently; "
            f"{recheck['n_mismatches']:,} disagreed with the original audit labels. "
            f"Delta was split with {pct(recheck['alpha_share'], 0)} for label-error bounds "
            f"and {pct(1.0 - recheck['alpha_share'], 0)} for audit-sampling bounds; {bounds_text}"
        )
        if method == "sequential_cp":
            lines.append("")
            lines.append(
                "The table gives the cumulative recheck counts at the final reported look; "
                "per-look counts appear in the look history below."
            )
        lines.append("")
        recheck_rows = []
        for s in recheck["strata"]:
            recheck_rows.append(
                [
                    s["stratum"],
                    f"{s['n_audited']:,}",
                    f"{s['n_rechecked']:,}",
                    f"{s['n_mismatches']:,}",
                    f"{s['max_mislabels']:,}",
                    f"{s['n_wrong_before']} -> {s['n_wrong_adjusted']}",
                    pct(s["upper_bound_before"], 2),
                    pct(s["upper_bound_after"], 2),
                ]
            )
        lines.append(
            table(
                [
                    "Stratum",
                    "Audited",
                    "Rechecked",
                    "Mismatches",
                    "Max mislabels",
                    "Wrong (audit -> adjusted)",
                    "Bound before",
                    "Bound after",
                ],
                recheck_rows,
            )
        )
        lines.append("")
    if method == "sequential_cp" and cert.get("sequential") is not None:
        seq = cert["sequential"]
        lines.append("## Sequential looks")
        lines.append("")
        stop_text = str(seq["stopping_look"]) if seq["stopping_look"] is not None else "none"
        lines.append(
            f"Pre-registered looks: {seq['n_looks']}; equal alpha spending "
            f"(delta/{seq['n_looks']} = {seq['alpha_per_look']:.4g} per look); "
            f"stopping look: {stop_text}."
        )
        lines.append("")
        rechecked_history = recheck is not None
        seq_rows = []
        for entry in seq["history"]:
            d = entry["decision"]
            bound_text = (
                pct(d["risk_upper_bound"], 2)
                if d.get("risk_upper_bound") is not None
                else "n/a"
            )
            if entry.get("stopped"):
                outcome = "certified, stopped"
            elif d.get("rule") is None:
                outcome = "no feasible set"
            else:
                outcome = "over budget"
            row = [
                str(entry["look"]),
                str(entry["new_labels"]),
                str(entry["n_labels"]),
                str(entry["n_wrong"]),
            ]
            if rechecked_history:
                row += [str(entry.get("n_rechecked", 0)), str(entry.get("n_mismatches", 0))]
            row += [
                f"{int(d.get('n_retained', 0)):,}",
                bound_text,
                outcome,
            ]
            seq_rows.append(row)
        headers = ["Look", "New labels", "Cumulative", "Wrong"]
        if rechecked_history:
            headers += ["Rechecked", "Mismatches"]
        headers += ["Retained", "Risk bound", "Outcome"]
        lines.append(table(headers, seq_rows))
        lines.append("")
    if method == "twostage_cp" and cert["pilot"] is not None:
        pilot = cert["pilot"]
        lines.append("## Pilot audit")
        lines.append("")
        lines.append(f"- Pilot labels: {pilot['n_labels']} (digest `{pilot['labels_digest']}`)")
        lines.append(
            f"- Pilot estimated wrong rate of the proposed set: {pct(pilot['estimated_risk'], 2)}"
        )
        rule = pilot["rule"]
        if rule is None:
            lines.append("- Pilot rule: retained nothing")
        elif rule["type"] == "threshold":
            lines.append(f"- Pilot rule: keep strata with S >= {rule['min_s']}")
        else:
            lines.append("- Pilot rule: keep a prefix of the pilot-ranked strata")
        lines.append("")
    rule = dec["rule"]
    if rule is not None:
        if rule["type"] == "threshold":
            lines.append(f"## Decision rule: keep strata with S >= {rule['min_s']}")
        else:
            lines.append("## Decision rule: keep a prefix of the ranked strata")
        lines.append("")
    if dec["retained_names"]:
        lines.append("Retained strata: " + ", ".join(f"`{n}`" for n in dec["retained_names"]))
        lines.append("")
    lines.append("## Strata")
    lines.append("")
    strata = cert["strata"]
    screened = screening is not None
    if method == "twostage_cp":
        if screened:
            headers = [
                "Stratum",
                "Accepted",
                "Flagged",
                "Clean weight",
                "Pilot n",
                "Pilot wrong",
                "Cert n",
                "Cert wrong",
                "Upper bound",
            ]
        else:
            headers = [
                "Stratum",
                "Weight",
                "Pilot n",
                "Pilot wrong",
                "Cert n",
                "Cert wrong",
                "Upper bound",
            ]
        rows = []
        for s in strata:
            ub = (
                pct(s["upper_bound"], 2)
                if s.get("in_pilot_rule") and s.get("upper_bound") is not None
                else "n/a"
            )
            row = [s["stratum"]]
            if screened:
                row += [f"{s.get('n_accepted', 0):,}", f"{s.get('n_flagged', 0):,}"]
            row += [
                f"{s['weight']:,}",
                s.get("pilot_n_audited", 0),
                s.get("pilot_n_wrong", 0),
                s["n_audited"],
                s["n_wrong"],
                ub,
            ]
            rows.append(row)
    else:
        if screened:
            headers = [
                "Stratum",
                "Accepted",
                "Flagged",
                "Clean weight",
                "Audited",
                "Wrong",
                "Rate",
                "Upper bound",
            ]
        else:
            headers = ["Stratum", "Weight", "Audited", "Wrong", "Rate", "Upper bound"]
        rows = []
        for s in strata:
            ub = pct(s["upper_bound"], 2) if s.get("upper_bound") is not None else "n/a"
            rate = pct(s["wrong_rate"], 2) if s["wrong_rate"] is not None else "n/a"
            row = [s["stratum"]]
            if screened:
                row += [f"{s.get('n_accepted', 0):,}", f"{s.get('n_flagged', 0):,}"]
            row += [f"{s['weight']:,}", s["n_audited"], s["n_wrong"], rate, ub]
            rows.append(row)
    lines.append(table(headers, rows))
    lines.append("")
    if cert["warnings"]:
        lines.append("## Warnings")
        lines.append("")
        for w in cert["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    if cert.get("assay_version"):
        lines.append(f"Produced by assay {cert['assay_version']}.")
        lines.append("")
    return "\n".join(lines)


def _compare(expected, actual, path: str, problems: list[str]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            problems.append(f"{path}: expected an object")
            return
        for key, value in expected.items():
            if key not in actual:
                problems.append(f"{path}.{key}: missing")
            else:
                _compare(value, actual[key], f"{path}.{key}", problems)
        extra = sorted(set(actual) - set(expected))
        for key in extra:
            problems.append(f"{path}.{key}: unexpected field")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            problems.append(f"{path}: expected a list")
            return
        if len(expected) != len(actual):
            problems.append(f"{path}: expected {len(expected)} entries, found {len(actual)}")
            return
        for i, (e, a) in enumerate(zip(expected, actual)):
            _compare(e, a, f"{path}[{i}]", problems)
        return
    if isinstance(expected, bool) or isinstance(actual, bool) or expected is None or actual is None:
        if expected != actual or type(expected) is not type(actual):
            problems.append(f"{path}: expected {expected!r}, found {actual!r}")
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if abs(float(expected) - float(actual)) > 1e-9:
            problems.append(f"{path}: expected {expected!r}, found {actual!r}")
        return
    if expected != actual:
        problems.append(f"{path}: expected {expected!r}, found {actual!r}")


@dataclass
class Verification:
    ok: bool
    problems: list[str]
    notes: list[str]


def verify_certificate(
    cert: dict,
    corpus: Corpus,
    labels: pd.DataFrame | None = None,
    pilot_labels: pd.DataFrame | None = None,
    keep: pd.DataFrame | None = None,
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
    recheck_labels: pd.DataFrame | None = None,
) -> Verification:
    """Recompute a certificate from the corpus and labels and compare.

    A screened certificate carries a `screening` block and needs the same
    judge labels to verify. A label-error protected certificate carries a
    `recheck` block and needs the same recheck labels to verify. Passing
    judge or recheck labels for a certificate that does not use them is an
    error rather than being ignored.
    """
    problems: list[str] = []
    notes: list[str] = []
    if not isinstance(cert, dict):
        return Verification(False, ["certificate is not a JSON object"], notes)
    if cert.get("schema") != CERT_SCHEMA:
        problems.append(f"schema: expected {CERT_SCHEMA!r}, found {cert.get('schema')!r}")
    method = cert.get("method")
    if method not in METHODS:
        problems.append(f"method: unknown method {method!r}")
        return Verification(False, problems, notes)
    params = cert.get("parameters")
    if not isinstance(params, dict):
        problems.append("parameters: missing or not an object")
        return Verification(False, problems, notes)
    if labels is None:
        problems.append("labels: this certificate cannot be verified without the audit labels")
        return Verification(False, problems, notes)
    if method == "twostage_cp" and pilot_labels is None:
        problems.append("pilot_labels: this certificate needs the pilot labels to verify")
        return Verification(False, problems, notes)
    if method == "sequential_cp" and "look" not in labels.columns:
        problems.append(
            "labels: this sequential certificate cannot be verified without the look column"
        )
        return Verification(False, problems, notes)
    has_screening = "screening" in cert
    if has_screening and judge_labels is None:
        problems.append(
            "judge_labels: this certificate has a screening block and cannot be verified "
            "without the judge labels"
        )
        return Verification(False, problems, notes)
    if not has_screening and judge_labels is not None:
        problems.append(
            "judge_labels: judge labels were given but the certificate has no screening block"
        )
        return Verification(False, problems, notes)
    if has_screening:
        actual_screen = cert.get("screening")
        if not isinstance(actual_screen, dict):
            problems.append("screening: missing or not an object")
            return Verification(False, problems, notes)
        try:
            given_digest = screen_corpus(corpus, judge_labels).digest
        except (AuditError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"judge_labels: {exc}")
            return Verification(False, problems, notes)
        if actual_screen.get("labels_digest") != given_digest:
            problems.append(
                "judge_labels: the judge labels file does not match the digest in the certificate"
            )
            return Verification(False, problems, notes)

    has_recheck = "recheck" in cert
    if has_recheck and method not in ("oneshot_cp", "sequential_cp"):
        problems.append(
            "recheck: only oneshot_cp and sequential_cp certificates can carry a recheck block"
        )
        return Verification(False, problems, notes)
    if has_recheck and recheck_labels is None:
        problems.append(
            "recheck_labels: this certificate has a recheck block and cannot be verified "
            "without the recheck labels"
        )
        return Verification(False, problems, notes)
    if not has_recheck and recheck_labels is not None:
        problems.append(
            "recheck_labels: recheck labels were given but the certificate has no recheck block"
        )
        return Verification(False, problems, notes)

    try:
        budget = float(params["budget"])
        delta = float(params["delta"])
        rule = params.get("rule", "threshold")
        if method == "twostage_cp":
            result = run_twostage(
                corpus,
                pilot_labels,
                labels,
                budget=budget,
                delta=delta,
                rule=rule,
                judge_labels=judge_labels,
            )
        elif method == "sequential_cp":
            result = run_sequential(
                corpus,
                labels,
                looks=int(params["looks"]),
                budget=budget,
                delta=delta,
                rule=rule,
                simultaneous=params.get("simultaneous", "bonferroni"),
                judge_labels=judge_labels,
                recheck_labels=recheck_labels,
                recheck_share=float(params.get("recheck_share", 0.5)),
            )
        elif method == "oneshot_cp":
            result = run_oneshot(
                corpus,
                labels,
                budget=budget,
                delta=delta,
                rule=rule,
                simultaneous=params.get("simultaneous", "bonferroni"),
                method="certified",
                judge_labels=judge_labels,
                recheck_labels=recheck_labels,
                recheck_share=float(params.get("recheck_share", 0.5)),
            )
        else:
            result = run_oneshot(
                corpus,
                labels,
                budget=budget,
                delta=delta,
                rule=rule,
                method="plugin",
                judge_labels=judge_labels,
            )
    except (AuditError, ValueError, KeyError, TypeError) as exc:
        problems.append(f"could not recompute the certificate: {exc}")
        return Verification(False, problems, notes)

    expected = result.certificate

    # Check labels first so a wrong labels file gives a clear message.
    actual_audit = cert.get("audit") or {}
    if actual_audit.get("labels_digest") != expected["audit"]["labels_digest"]:
        problems.append("labels: the labels file does not match the digest in the certificate")
    if method == "twostage_cp":
        actual_pilot = cert.get("pilot") or {}
        if actual_pilot.get("labels_digest") != expected["pilot"]["labels_digest"]:
            problems.append("pilot_labels: the pilot labels file does not match the digest in the certificate")
    if method == "sequential_cp":
        if actual_audit.get("look_digest") != expected["audit"].get("look_digest"):
            problems.append(
                "labels: the look assignments do not match the look digest in the certificate"
            )
    if "screening" in expected:
        actual_screen = cert.get("screening")
        if not isinstance(actual_screen, dict):
            actual_screen = {}
        if actual_screen.get("labels_digest") != expected["screening"]["labels_digest"]:
            problems.append(
                "judge_labels: the judge labels file does not match the digest in the certificate"
            )
    if "recheck" in expected:
        actual_recheck = cert.get("recheck")
        if not isinstance(actual_recheck, dict):
            actual_recheck = {}
        if actual_recheck.get("labels_digest") != expected["recheck"]["labels_digest"]:
            problems.append(
                "recheck_labels: the recheck labels file does not match the digest in the certificate"
            )
    if problems:
        return Verification(False, problems, notes)

    checked_top = [
        "method",
        "certified",
        "corpus",
        "parameters",
        "audit",
    ]
    if "screening" in expected:
        checked_top.append("screening")
    if "recheck" in expected:
        checked_top.append("recheck")
    checked_top += ["strata"]
    if "sequential" in expected:
        checked_top.append("sequential")
    checked_top += ["pilot", "decision", "guarantee"]
    for key in checked_top:
        if key not in cert:
            problems.append(f"{key}: missing")
            continue
        _compare(expected[key], cert[key], key, problems)
    allowed = set(expected) | {"created_at", "warnings", "assay_version"}
    for key in sorted(set(cert) - allowed):
        problems.append(f"{key}: unexpected field")
    if cert.get("assay_version") and cert.get("assay_version") != __version__:
        notes.append(
            f"Certificate was produced by assay {cert.get('assay_version')}; recomputed with {__version__}."
        )

    if cert.get("certified") is True and method in ("oneshot_cp", "twostage_cp", "sequential_cp"):
        bound = expected["decision"]["risk_upper_bound"]
        if bound is None or bound > budget + 1e-12:
            problems.append("guarantee: certified is true but the recomputed bound exceeds the budget")
    if method == "sequential_cp" and isinstance(cert.get("sequential"), dict):
        stopping = expected["sequential"].get("stopping_look")
        if stopping is not None:
            notes.append(
                f"Sequential certificate: {expected['sequential']['n_looks']} pre-registered "
                f"look(s), stopped at look {stopping}."
            )
    if "screening" in expected:
        notes.append(
            "Certificate is judge-screened: the guarantee covers the retained judge-clean pool; "
            "judge accuracy is not assumed."
        )
    if "recheck" in expected:
        notes.append(
            "Label-error recheck: "
            f"{expected['recheck']['n_mismatches']} mismatch(es) among "
            f"{expected['recheck']['n_labels']} rechecked labels; recheck labels are assumed correct."
        )
    if method == "plugin":
        notes.append("Method is plugin: the numbers are point estimates and no risk guarantee is claimed.")
    elif cert.get("certified") is False:
        bound = expected["decision"]["risk_upper_bound"]
        if bound is None:
            notes.append("Not certified: no candidate rule met the budget.")
        else:
            notes.append(
                f"Not certified: the recomputed upper bound is {pct(bound, 2)} "
                f"against a budget of {pct(budget, 2)}."
            )

    if keep is not None:
        if "trace_id" not in keep.columns or "keep" not in keep.columns:
            problems.append("keep: file must have trace_id and keep columns")
        elif result.keep is None:
            problems.append("keep: the certificate has no retained selection to check against")
        else:
            expected_keep = result.keep
            actual = keep[["trace_id", "keep"]].copy()
            actual["trace_id"] = actual["trace_id"].astype(str)
            merged = expected_keep.merge(
                actual, on="trace_id", how="outer", suffixes=("_expected", "_found"), indicator=True
            )
            if (merged["_merge"] != "both").any():
                problems.append("keep: the set of trace ids does not match the certified selection")
            else:
                mismatch = int(
                    (merged["keep_expected"].astype(int) != merged["keep_found"].astype(int)).sum()
                )
                if mismatch:
                    problems.append(f"keep: {mismatch} rows disagree with the certified selection")
        if cert.get("decision", {}).get("keep_digest") != expected["decision"]["keep_digest"]:
            problems.append("keep: the keep digest in the certificate does not match the recomputed selection")
    return Verification(ok=not problems, problems=problems, notes=notes)
