"""Markdown reports on a corpus, with or without audit labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from assay.certify import audit_counts, candidate_masks, choose_rule, plugin_scores, simultaneous_bounds
from assay.corpus import Corpus, stratum_label
from assay.format import num, pct, table
from assay.judge import JudgeScreen, screen_corpus, screening_block
from assay.stats import weighted_mean

SENSITIVITY_FPR = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
SENSITIVITY_TPR = (0.85, 0.90, 0.95, 0.99)


def implied_risk(q_bar: float, tpr: float, fpr: float) -> float | None:
    """Wrong share among accepted traces for a homogeneous verifier.

    tau = f (t - q_bar) / ((t - f) q_bar), from q_bar = f + (t - f) E[p].
    Returns None when the pair (tpr, fpr) cannot produce q_bar.
    """
    if not (tpr > fpr and tpr >= q_bar and fpr <= q_bar):
        return None
    if tpr == fpr or q_bar <= 0.0:
        return None
    return float(fpr * (tpr - q_bar) / ((tpr - fpr) * q_bar))


def breakeven_fpr(q_bar: float, tpr: float, budget: float) -> float | None:
    """Largest false accept rate whose implied risk stays within budget."""
    if tpr < q_bar or tpr <= 0.0:
        return None
    return float(budget * q_bar * tpr / (tpr - q_bar * (1.0 - budget)))


def _corpus_section(corpus: Corpus) -> list[str]:
    lines = ["## Corpus", ""]
    acc_rate = corpus.n_accepted / corpus.n_traces if corpus.n_traces else 0.0
    zero_prompts = int((corpus.prompts["S"] == 0).sum())
    lines.append(
        f"{corpus.n_prompts:,} prompts, {corpus.n_traces:,} traces, {corpus.n_accepted:,} accepted "
        f"by the verifier ({pct(acc_rate)} of traces)."
    )
    if zero_prompts:
        lines.append(
            f"{zero_prompts:,} prompts ({pct(zero_prompts / corpus.n_prompts)}) had no accepted trace; "
            "they are not part of the accepted pool."
        )
    lines.append("")
    k_table = (
        corpus.prompts.groupby("K")
        .agg(prompts=("prompt_id", "size"), accepted=("S", "sum"))
        .reset_index()
        .sort_values("K")
    )
    lines.append("### Traces per prompt (K)")
    lines.append("")
    lines.append(
        table(
            ["K", "Prompts", "Accepted traces"],
            [[int(r.K), f"{int(r.prompts):,}", f"{int(r.accepted):,}"] for r in k_table.itertuples()],
        )
    )
    lines.append("")
    return lines


def _strata_section(corpus: Corpus) -> list[str]:
    strata = corpus.strata
    total = float(strata["n_traces"].sum())
    prompts_total = float(strata["n_prompts"].sum())
    lines = ["### Strata", ""]
    rows = []
    for r in strata.itertuples(index=False):
        key = (r.group, int(r.K), int(r.S))
        rows.append(
            [
                f"`{stratum_label(key)}`",
                f"{int(r.n_prompts):,}",
                f"{int(r.n_traces):,}",
                pct(r.n_traces / total),
                pct(r.n_prompts / prompts_total),
            ]
        )
    lines.append(table(["Stratum", "Prompts", "Accepted traces", "Share of accepted", "Share of prompts"], rows))
    lines.append("")
    return lines


def _weighting_section(corpus: Corpus) -> list[str]:
    strata = corpus.strata
    single = strata[strata["S"] == 1]
    single_traces = float(single["n_traces"].sum())
    total_traces = float(strata["n_traces"].sum())
    single_prompts = float(single["n_prompts"].sum())
    total_prompts = float(strata["n_prompts"].sum())
    lines = ["## Weighting", ""]
    lines.append(
        "The same pool looks different depending on how training weights it. Counting every "
        "accepted trace once, singleton strata (S = 1) contribute "
        f"{pct(single_traces / total_traces)} of the pool. Prompt balancing gives each prompt's "
        "accepted traces weight 1/S, which lifts the singleton share to "
        f"{pct(single_prompts / total_prompts)}. If the verifier is more often wrong on traces its "
        "prompt-mates did not support, prompt balancing moves weight toward the noisier traces."
    )
    lines.append("")
    return lines


def _sensitivity_section(corpus: Corpus, budget: float) -> list[str]:
    q_bar = corpus.n_accepted / corpus.n_traces if corpus.n_traces else 0.0
    lines = ["## Sensitivity without labels", ""]
    lines.append(
        "Verifier verdicts alone do not identify the wrong rate: a verifier that accepts more "
        "traces falsely looks the same on these files. The table below is a model-based check, "
        "not a certificate. It assumes one true positive rate t and one false positive rate f "
        "for every trace, and uses only the observed acceptance rate "
        f"q = {num(q_bar, 3)}. Under that model the wrong share of the accepted pool is "
        "tau = f (t - q) / ((t - f) q)."
    )
    lines.append("")
    header = ["false accept f \\ true accept t"] + [num(t, 2) for t in SENSITIVITY_TPR]
    rows = []
    for f in SENSITIVITY_FPR:
        row = [num(f, 2)]
        for t in SENSITIVITY_TPR:
            value = implied_risk(q_bar, t, f)
            row.append("n/a" if value is None else pct(value, 2))
        rows.append(row)
    lines.append(table(header, rows))
    lines.append("")
    rows = []
    for t in SENSITIVITY_TPR:
        f_star = breakeven_fpr(q_bar, t, budget)
        rows.append([num(t, 2), "n/a" if f_star is None else pct(f_star, 1)])
    lines.append(
        f"For a budget of {pct(budget, 1)}, the implied wrong rate of the whole accepted pool stays "
        "within budget as long as the false accept rate is below:"
    )
    lines.append("")
    lines.append(table(["true accept t", "break-even false accept f"], rows))
    lines.append("")
    lines.append(
        "This says nothing about individual strata. Errors can be concentrated in the singleton "
        "strata while the overall pool looks clean, which is the case a gold audit is for."
    )
    lines.append("")
    return lines


def _screening_section(corpus: Corpus, screen) -> list[str]:
    block = screening_block(screen)
    lines = ["## Judge screening", ""]
    lines.append(
        f"The judge labeled {block['n_clean']:,} of {block['n_accepted']:,} accepted traces 1 "
        f"(candidate for retention); {block['n_flagged']:,} were flagged "
        f"({block['n_uncertain']:,} as UNCERTAIN) and are left out of the audited pool."
    )
    lines.append(f"Judge labels digest: `{block['labels_digest']}`.")
    lines.append("")
    rows = []
    for i, key in enumerate(corpus.keys):
        rows.append(
            [
                f"`{stratum_label(key)}`",
                f"{int(screen.accepted_counts[i]):,}",
                f"{int(screen.clean_counts[i]):,}",
                f"{int(screen.flagged_counts[i]):,}",
            ]
        )
    lines.append(table(["Stratum", "Accepted", "Judge-clean", "Flagged"], rows))
    lines.append("")
    lines.append(
        "Judge accuracy is not assumed. The judge only fixes the finite pool the human audit "
        "samples from and retention covers: flagged traces are left out of the retained pool, "
        "while errors the judge missed remain for the audit to find."
    )
    lines.append("")
    return lines


def _audit_section(
    corpus: Corpus,
    labels: pd.DataFrame,
    *,
    budget: float,
    delta: float,
    rule: str,
    simultaneous: str,
    screen=None,
) -> list[str]:
    counts = audit_counts(corpus, labels, screen=screen)
    estimates = plugin_scores(counts)
    upper, alpha = simultaneous_bounds(counts, delta, simultaneous)
    W = counts.weights
    total = counts.total_weight if counts.total_weight is not None else float(W.sum())

    lines = ["## Audit", ""]
    lines.append(
        f"{int(counts.n_labels)} labels, {int(counts.n_wrong)} of them wrong "
        f"({pct(counts.n_wrong / counts.n_labels)} of labelled traces)."
    )
    if screen is not None:
        lines.append(
            f"Labels come from the judge-clean pool ({int(W.sum()):,} traces); judge-flagged "
            "accepted traces are neither audited nor retained."
        )
    lines.append("")
    rows = []
    for i, key in enumerate(counts.keys):
        n_i = int(counts.n[i])
        row = [f"`{stratum_label(key)}`"]
        if screen is not None:
            row += [f"{int(screen.accepted_counts[i]):,}", f"{int(screen.flagged_counts[i]):,}"]
        row += [
            f"{int(W[i]):,}",
            n_i,
            int(counts.x[i]),
            pct(counts.x[i] / n_i, 2) if n_i else "n/a",
            pct(estimates[i], 2),
            num(upper[i], 4) if n_i else "n/a",
        ]
        rows.append(row)
    if screen is not None:
        headers = [
            "Stratum",
            "Accepted",
            "Flagged",
            "Clean weight",
            "Audited",
            "Wrong",
            "Raw rate",
            "Smoothed estimate",
            "Upper bound",
        ]
    else:
        headers = ["Stratum", "Weight", "Audited", "Wrong", "Raw rate", "Smoothed estimate", "Upper bound"]
    lines.append(table(headers, rows))
    lines.append("")
    lines.append(
        f"Upper bounds hold simultaneously over all strata at confidence {pct(1.0 - delta, 0)} "
        f"({simultaneous} calibration)."
    )
    lines.append("")

    unaudited = (counts.n == 0) & (W > 0)
    if counts.n_labels > 0:
        tau_uni = weighted_mean(estimates, W)
        prompt_weights = W / np.array([int(k[2]) for k in counts.keys], dtype=float)
        tau_bal = weighted_mean(estimates, prompt_weights)
        caveat = " (unaudited strata count as wholly wrong)" if unaudited.any() else ""
        pool_name = "judge-clean pool" if screen is not None else "full accepted pool"
        lines.append(
            f"Smoothed estimate of the wrong rate of the {pool_name}{caveat}: {pct(tau_uni, 2)} "
            f"when every accepted trace counts once, {pct(tau_bal, 2)} when prompts are weighted equally."
        )
        lines.append("")

    lines.append(f"### Candidate rules at budget {pct(budget, 1)}")
    lines.append("")
    clean_mass = W * (1.0 - estimates)
    clean_total = float(clean_mass.sum())
    rows = []
    for name, _descriptor, mask in candidate_masks(counts, upper, rule):
        weight = float(W[mask].sum())
        if weight <= 0:
            continue
        est = weighted_mean(estimates[mask], W[mask])
        bound = weighted_mean(upper[mask], W[mask])
        clean_kept = float(clean_mass[mask].sum() / clean_total) if clean_total > 0 else 0.0
        rows.append(
            [
                name,
                f"{int(round(weight)):,}",
                pct(weight / total),
                pct(est, 2),
                pct(bound, 2),
                "yes" if bound <= budget + 1e-12 else "no",
                pct(clean_kept),
            ]
        )
    lines.append(
        table(
            ["Rule", "Retained", "Kept share", "Est. wrong rate", "Upper bound", "Within budget", "Est. clean traces kept"],
            rows,
        )
    )
    lines.append("")
    choice = choose_rule(counts, upper, budget, rule)
    if choice["chosen"] is None:
        lines.append(
            f"No candidate rule is certified at budget {pct(budget, 1)} with these labels. "
            "The `assay plan` command estimates how many labels would be needed."
        )
    else:
        kept = choice["retained_weight"]
        if screen is None:
            lines.append(
                f"Certified rule: keep {choice['candidates'][choice['chosen']]['name']}; "
                f"{int(round(kept)):,} accepted traces ({pct(kept / total)}) with an upper bound of "
                f"{pct(choice['risk_score'], 2)} wrong, at {pct(1.0 - delta, 0)} confidence."
            )
        else:
            lines.append(
                f"Certified rule: keep {choice['candidates'][choice['chosen']]['name']}; "
                f"{int(round(kept)):,} judge-clean accepted traces ({pct(kept / total)} of all "
                f"accepted traces) with an upper bound of {pct(choice['risk_score'], 2)} wrong, "
                f"at {pct(1.0 - delta, 0)} confidence."
            )
    lines.append("")
    if unaudited.any():
        missing = [
            stratum_label(k)
            for k, n_i, eligible in zip(counts.keys, counts.n, W > 0)
            if eligible and n_i == 0
        ]
        prefix = (
            "Strata with no labels get an upper bound of 1.0 and cannot be certified into the kept set: "
            if screen is None
            else "Judge-clean strata with no labels get an upper bound of 1.0 and cannot be certified into the kept set: "
        )
        lines.append(prefix + ", ".join(missing))
        lines.append("")
    return lines


def build_report(
    corpus: Corpus,
    labels: pd.DataFrame | None = None,
    *,
    budget: float = 0.05,
    delta: float = 0.1,
    rule: str = "threshold",
    simultaneous: str = "bonferroni",
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
) -> str:
    """Render a markdown report for a corpus, optionally with audit labels.

    With `judge_labels`, the report describes the judge screen and, when
    audit labels are also given, evaluates the judge-clean pool.
    """
    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None
    lines = ["# Assay report", ""]
    lines.extend(_corpus_section(corpus))
    lines.extend(_strata_section(corpus))
    lines.extend(_weighting_section(corpus))
    if screen is not None:
        lines.extend(_screening_section(corpus, screen))
    if labels is None:
        lines.extend(_sensitivity_section(corpus, budget))
    else:
        lines.extend(
            _audit_section(
                corpus,
                labels,
                budget=budget,
                delta=delta,
                rule=rule,
                simultaneous=simultaneous,
                screen=screen,
            )
        )
    return "\n".join(lines).rstrip() + "\n"
