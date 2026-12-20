"""Audit counts, exact upper bounds, and rule selection.

This module contains the statistical core of Assay. It works on arrays
indexed by stratum and knows nothing about files, JSON, or the CLI.

Selection rule
--------------
Every certified method builds simultaneous one-sided upper bounds U_s on
the stratum wrong rates tau_s, each exact for the simple random sample drawn
without replacement from that stratum's W_s accepted traces. A candidate
retained set G is feasible when the weighted average of U_s over G is at most
the budget. On the event that all bounds hold (probability at least
1 - delta), the true wrong share of the retained pool is at most that same
weighted average, for whichever candidate the rule picked. Because the event
covers every stratum at once, the rule may choose G from the data, which is
what makes threshold rules, rankings, and the two stage design all fit in one
argument.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from assay.corpus import Corpus, StratumKey, stratum_label
from assay.judge import JudgeScreen
from assay.stats import hypergeom_upper, jeffreys_rate, simultaneous_alphas, weighted_mean

RULES = ("threshold", "ranked")


@dataclass
class AuditCounts:
    """Per stratum audit counts and corpus weights.

    keys: stratum key for each row, in the canonical corpus order.
    weights: W_s, the number of accepted traces in the stratum. With judge
        screening these are the judge-clean counts C_s, the pool the audit
        samples from and the rule may retain.
    n_prompts: number of prompts in the stratum.
    n: number of audited traces with a gold label.
    x: number of those audited traces whose gold label is wrong.
    total_weight: the denominator for retained shares when it differs from
        sum(weights). With judge screening it is the number of accepted traces
        before screening, so `fraction_retained` stays a share of the corpus.
    """

    keys: list[StratumKey]
    weights: np.ndarray
    n_prompts: np.ndarray
    n: np.ndarray
    x: np.ndarray
    total_weight: float | None = None

    @property
    def m(self) -> int:
        return len(self.keys)

    @property
    def n_labels(self) -> int:
        return int(self.n.sum())

    @property
    def n_wrong(self) -> int:
        return int(self.x.sum())


def audit_counts(
    corpus: Corpus, labels: pd.DataFrame, screen: JudgeScreen | None = None
) -> AuditCounts:
    """Join gold labels to the corpus and count wrong labels per stratum.

    Without `screen`, stratum weights are the accepted trace counts. With a
    judge screen, weights are the judge-clean counts, labels on judged-flagged
    traces are rejected, and `total_weight` records the original accepted
    count for share calculations.
    """
    if "trace_id" not in labels.columns or "gold" not in labels.columns:
        raise ValueError("labels must have trace_id and gold columns")
    if len(labels) == 0:
        raise ValueError("labels table is empty")
    ids = labels["trace_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError("labels contain duplicate trace ids")
    gold = pd.to_numeric(labels["gold"], errors="coerce")
    if gold.isna().any() or not gold.isin([0, 1]).all():
        raise ValueError("gold labels must be 0 (wrong) or 1 (correct)")

    keys = corpus.keys
    index = {key: i for i, key in enumerate(keys)}
    traces = corpus.traces
    tids = traces["trace_id"].astype(str).to_numpy()
    if corpus.has_group:
        trace_keys = list(zip(traces["group"], traces["K"].astype(int), traces["S"].astype(int)))
    else:
        trace_keys = [(None, int(k), int(s)) for k, s in zip(traces["K"], traces["S"])]

    lookup = pd.DataFrame(
        {
            "trace_id": tids,
            "accepted": traces["accepted"].to_numpy(dtype=bool),
            "_idx": [index.get(k, -1) if ok else -1 for k, ok in zip(trace_keys, traces["accepted"])],
        }
    )
    joined = pd.DataFrame({"trace_id": ids.to_numpy(), "gold": gold.astype(int).to_numpy()}).merge(
        lookup, on="trace_id", how="left"
    )
    unknown = joined["_idx"].isna()
    if unknown.any():
        raise ValueError(f"labels refer to trace ids not in the corpus: {joined.loc[unknown, 'trace_id'].tolist()[:5]!r}")
    rejected = joined["_idx"].to_numpy() < 0
    if rejected.any():
        examples = joined.loc[rejected, "trace_id"].tolist()[:5]
        raise ValueError(f"labels refer to traces the verifier rejected, which are not in any stratum: {examples!r}")
    if screen is not None:
        not_clean = joined["trace_id"].astype(str).map(lambda tid: tid not in screen.clean_ids)
        if not_clean.any():
            examples = joined.loc[not_clean, "trace_id"].tolist()[:5]
            raise ValueError(
                "labels include traces the judge did not mark clean; the audit only samples "
                f"judge-clean traces: {examples!r}"
            )

    idx = joined["_idx"].to_numpy(dtype=int)
    m = len(keys)
    n = np.bincount(idx, minlength=m).astype(int)
    x = np.bincount(idx[joined["gold"].to_numpy() == 0], minlength=m).astype(int)
    if screen is None:
        weights = corpus.weights.astype(float)
        total_weight = None
    else:
        weights = screen.clean_counts.astype(float)
        total_weight = float(screen.accepted_counts.sum())
    return AuditCounts(
        keys=keys,
        weights=weights,
        n_prompts=corpus.strata["n_prompts"].to_numpy(dtype=int),
        n=n,
        x=x,
        total_weight=total_weight,
    )


def plugin_scores(counts: AuditCounts) -> np.ndarray:
    """Smoothed wrong-rate estimates. Strata without labels get 1.0.

    Treating an unaudited stratum as fully wrong is deliberately pessimistic:
    nothing in the data says it is clean, so it is never selected into a
    plugin rule and its upper bound is 1.0 in a certified rule.
    """
    scores = np.ones(counts.m, dtype=float)
    has = counts.n > 0
    scores[has] = jeffreys_rate(counts.x[has], counts.n[has])
    return scores


def simultaneous_bounds(counts: AuditCounts, delta: float, method: str = "bonferroni"):
    """One-sided exact upper bounds holding for all strata at once.

    Each bound inverts the hypergeometric law of the audit sample in that
    stratum (weight W_s, n_s audited, x_s wrong) at level alpha_s. With
    independent samples across strata, Bonferroni or Sidak levels make the
    bounds hold simultaneously with probability at least 1 - delta. A stratum
    with no labels keeps the vacuous bound 1.0.
    """
    alphas = simultaneous_alphas(counts.m, delta, method)
    upper = np.ones(counts.m, dtype=float)
    has = counts.n > 0
    upper[has] = hypergeom_upper(
        counts.x[has], counts.n[has], counts.weights[has], alphas[has]
    )
    return upper, alphas


def _key_order(key: StratumKey):
    return ("" if key[0] is None else str(key[0]), int(key[1]), int(key[2]))


def candidate_masks(counts: AuditCounts, score: np.ndarray, rule: str) -> list[tuple[str, dict, np.ndarray]]:
    """Nested candidate retained sets, from most inclusive to least.

    threshold: {strata with S >= s0} for each distinct S in the corpus.
    ranked: prefixes of the strata sorted by score, cleanest first.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; use one of {RULES}")
    score = np.asarray(score, dtype=float)
    S_values = np.array([int(k[2]) for k in counts.keys])
    positive = counts.weights > 0
    out: list[tuple[str, dict, np.ndarray]] = []
    if rule == "threshold":
        for s0 in sorted(set(S_values[positive].tolist())):
            mask = (S_values >= s0) & positive
            out.append((f"S>={s0}", {"type": "threshold", "min_s": int(s0)}, mask))
    else:
        eligible = [i for i in range(counts.m) if positive[i]]
        order = sorted(
            eligible, key=lambda i: (float(score[i]), _key_order(counts.keys[i]))
        )
        mask = np.zeros(counts.m, dtype=bool)
        for k, i in enumerate(order, start=1):
            mask = mask.copy()
            mask[i] = True
            out.append((f"top {k}", {"type": "ranked", "order": [stratum_label(counts.keys[j]) for j in order]}, mask))
    return out


def choose_rule(counts: AuditCounts, score: np.ndarray, budget: float, rule: str = "threshold") -> dict:
    """Pick the largest nested candidate whose weighted score is within budget.

    `score` is a per-stratum upper bound for a certified rule, or a point
    estimate for a plugin rule. Candidates with no retainable weight (for
    example a stratum whose judge-clean count is zero) are never feasible or
    chosen. Among positive-weight candidates the feasible one with the most
    retained weight wins; ties keep the earlier, more inclusive candidate.
    """
    if not 0.0 < budget < 1.0:
        raise ValueError(f"budget must lie in (0, 1), got {budget}")
    score = np.asarray(score, dtype=float)
    candidates = []
    best_idx = None
    best_weight = -1.0
    for name, descriptor, mask in candidate_masks(counts, score, rule):
        weight = float(counts.weights[mask].sum())
        if weight > 0:
            risk = weighted_mean(score[mask], counts.weights[mask])
            feasible = bool(risk <= budget + 1e-12)
        else:
            risk = 0.0
            feasible = False
        if feasible and weight > best_weight:
            best_idx = len(candidates)
            best_weight = weight
        candidates.append(
            {
                "name": name,
                "rule": descriptor,
                "mask": mask,
                "weight": weight,
                "risk_score": float(risk),
                "feasible": feasible,
            }
        )
    if best_idx is None:
        chosen_mask = np.zeros(counts.m, dtype=bool)
        chosen_rule = None
        chosen_score = 0.0
    else:
        chosen_mask = candidates[best_idx]["mask"]
        chosen_rule = candidates[best_idx]["rule"]
        chosen_score = candidates[best_idx]["risk_score"]
    for i, cand in enumerate(candidates):
        cand["chosen"] = i == best_idx
    return {
        "rule_type": rule,
        "chosen": best_idx,
        "rule": chosen_rule,
        "mask": chosen_mask,
        "retained_weight": float(counts.weights[chosen_mask].sum()),
        "risk_score": float(chosen_score),
        "candidates": candidates,
    }


def retained_indices(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask)
