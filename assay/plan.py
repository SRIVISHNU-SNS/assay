"""Audit size planning by simulation.

The planner answers a practical question: if the stratum wrong rates were
equal to the pilot estimates, how many labels would a certified rule need
before it keeps a useful share of the corpus? It is a planning guide, not a
source of guarantees. The guarantee comes from an actual audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from assay.audit import allocate_capped
from assay.certify import AuditCounts, audit_counts, candidate_masks
from assay.corpus import Corpus, stratum_label
from assay.format import pct, table
from assay.judge import JudgeScreen, screen_corpus, screening_block
from assay.stats import hypergeom_upper, jeffreys_rate


def _pilot_choice_vector(
    X: np.ndarray, n: np.ndarray, weights: np.ndarray, budget: float, rule: str, keys
) -> np.ndarray:
    """Chosen candidate mask for each replicate, from pilot counts.

    Returns an integer matrix R x M with booleans.
    """
    R, M = X.shape
    est = np.ones((R, M), dtype=float)
    alive = n > 0
    est[:, alive] = (X[:, alive] + 0.5) / (n[alive][None, :] + 1.0)
    counts = AuditCounts(keys=keys, weights=weights, n_prompts=np.ones(M, dtype=int), n=n, x=np.zeros(M, dtype=int))
    out = np.zeros((R, M), dtype=bool)
    if rule == "threshold":
        candidates = [(mask, float(weights[mask].sum())) for _, _, mask in candidate_masks(counts, est[0], "threshold")]
        best_weight = np.full(R, -1.0)
        for mask, weight in candidates:
            if weight <= 0:
                continue
            wsum = float(weights[mask].sum())
            risk = (est[:, mask] * weights[mask][None, :]).sum(axis=1) / wsum
            feasible = risk <= budget + 1e-12
            take = feasible & (weight > best_weight)
            out[take] = mask[None, :]
            best_weight[take] = weight
    else:
        positive = np.flatnonzero(weights > 0)
        for r in range(R):
            if len(positive) == 0:
                break
            order = positive[np.argsort(est[r, positive], kind="stable")]
            cw = np.cumsum(weights[order])
            cb = np.cumsum(weights[order] * est[r][order])
            ok = np.flatnonzero(cb / cw <= budget + 1e-12)
            if len(ok):
                keep = order[: ok.max() + 1]
                out[r, keep] = True
    return out


def plan_audit(
    corpus: Corpus,
    tau,
    *,
    budget: float,
    delta: float,
    sizes,
    method: str = "certified",
    allocation: str = "equal",
    pilot_fraction: float = 1.0 / 3.0,
    rule: str = "threshold",
    replicates: int = 2000,
    target_fraction: float = 0.5,
    simultaneous: str = "bonferroni",
    seed: int = 0,
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
) -> dict:
    """Simulate certified audits of several sizes under assumed stratum risks.

    tau: per-stratum wrong rates (array of length equal to the number of
        strata, or a scalar applied to every stratum). A common choice is the
        Jeffreys estimate from a pilot audit. The rate is turned into a whole
        number of wrong traces in each stratum (D = round(tau * W)), so the
        simulation matches the finite-population sampling design: one-shot
        audits draw a simple random sample without replacement, bounds invert
        the hypergeometric law of that sample, and the two-stage
        certification sample is drawn from the traces left over by the pilot.
    method: "certified" for the one-shot rule, "twostage" for a pilot that
        picks the rule plus a fresh certification audit.
    sizes: total label counts to evaluate.
    judge_labels: optional judge labels table or `JudgeScreen`. The simulated
        pool is the judge-clean accepted traces, W is the judge-clean count per
        stratum, and kept shares use all accepted traces in the corpus as the
        denominator.
    """
    if method not in ("certified", "twostage"):
        raise ValueError("method must be 'certified' or 'twostage'")
    if not 0.0 < budget < 1.0:
        raise ValueError(f"budget must lie in (0, 1), got {budget}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if not 0.0 < pilot_fraction < 1.0:
        raise ValueError("pilot_fraction must lie in (0, 1)")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if rule not in ("threshold", "ranked"):
        raise ValueError("rule must be 'threshold' or 'ranked'")
    if simultaneous not in ("bonferroni", "sidak"):
        raise ValueError("simultaneous must be 'bonferroni' or 'sidak'")

    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None
    keys = corpus.keys
    M = len(keys)
    if screen is None:
        W_int = np.rint(corpus.weights.astype(float)).astype(np.int64)
        total_weight = float(W_int.sum())
    else:
        W_int = screen.clean_counts.astype(np.int64)
        total_weight = float(screen.accepted_counts.sum())
    W = W_int.astype(float)
    tau_arr = np.broadcast_to(np.asarray(tau, dtype=float), (M,)).astype(float)
    if np.any(tau_arr < 0) or np.any(tau_arr > 1):
        raise ValueError("assumed risks must lie in [0, 1]")
    D = np.clip(np.rint(tau_arr * W), 0, W).astype(np.int64)
    tau_eff = np.divide(D, W, out=np.zeros(M, dtype=float), where=W > 0)
    S_values = np.array([int(k[2]) for k in keys])

    rows = []
    for m in sizes:
        m = int(m)
        if m <= 0:
            raise ValueError("audit sizes must be positive")
        if m > int(W_int.sum()):
            pool_name = "accepted" if screen is None else "judge-clean accepted"
            raise ValueError(
                f"audit size {m} exceeds the {int(W_int.sum())} {pool_name} traces in the corpus"
            )
        if method == "certified":
            pilot_labels = 0
            cert_labels = m
            rng = np.random.default_rng([seed, m, 0])
            n_s = allocate_capped(m, W, W_int, allocation)
            X = rng.hypergeometric(
                np.broadcast_to(D[None, :], (replicates, M)),
                np.broadcast_to((W_int - D)[None, :], (replicates, M)),
                np.broadcast_to(n_s[None, :], (replicates, M)),
            )
            alpha = (delta / M) if simultaneous == "bonferroni" else (1.0 - (1.0 - delta) ** (1.0 / M))
            U = np.ones((replicates, M), dtype=float)
            alive = n_s > 0
            if alive.any():
                U[:, alive] = hypergeom_upper(
                    X[:, alive],
                    np.broadcast_to(n_s[alive], (replicates, int(alive.sum()))),
                    np.broadcast_to(W_int[alive], (replicates, int(alive.sum()))),
                    alpha,
                )
            kept_weights = np.zeros(replicates)
            kept_risk = np.zeros(replicates)
            if rule == "threshold":
                candidates = sorted(set(S_values.tolist()))
                masks = []
                for s0 in candidates:
                    mask = (S_values >= s0) & (W > 0)
                    weight = float(W[mask].sum())
                    if weight > 0:
                        masks.append((mask, weight))
                best_idx = np.full(replicates, -1)
                best_weight = np.full(replicates, -1.0)
                for j, (mask, weight) in enumerate(masks):
                    bound = (U[:, mask] * W[mask][None, :]).sum(axis=1) / weight
                    take = (bound <= budget + 1e-12) & (weight > best_weight)
                    best_idx[take] = j
                    best_weight[take] = weight
                for j, (mask, weight) in enumerate(masks):
                    sel = best_idx == j
                    if sel.any():
                        kept_weights[sel] = weight
                        kept_risk[sel] = float((W[mask] * tau_eff[mask]).sum() / weight)
            else:
                positive = np.flatnonzero(W > 0)
                for r in range(replicates):
                    if len(positive) == 0:
                        break
                    order = positive[np.argsort(U[r, positive], kind="stable")]
                    cw = np.cumsum(W[order])
                    cb = np.cumsum(W[order] * U[r][order])
                    ok = np.flatnonzero(cb / cw <= budget + 1e-12)
                    if len(ok):
                        keep = order[: ok.max() + 1]
                        kept_weights[r] = float(W[keep].sum())
                        kept_risk[r] = float((W[keep] * tau_eff[keep]).sum() / kept_weights[r])
        else:
            pilot_labels = max(min(m, M), int(round(m * pilot_fraction)))
            pilot_labels = min(pilot_labels, m)
            cert_labels = m - pilot_labels
            rng = np.random.default_rng([seed, m, 1])
            n1 = allocate_capped(pilot_labels, W, W_int, "equal")
            X1 = rng.hypergeometric(
                np.broadcast_to(D[None, :], (replicates, M)),
                np.broadcast_to((W_int - D)[None, :], (replicates, M)),
                np.broadcast_to(n1[None, :], (replicates, M)),
            )
            chosen = _pilot_choice_vector(X1, n1, W, budget, rule, keys)
            kept_weights = np.zeros(replicates)
            kept_risk = np.zeros(replicates)
            patterns: dict[bytes, tuple] = {}
            for r in range(replicates):
                sel = chosen[r]
                if not sel.any():
                    continue
                code = sel.tobytes()
                if code not in patterns:
                    idx = np.flatnonzero(sel)
                    k = len(idx)
                    rem = W_int[idx] - n1[idx]
                    if cert_labels > 0:
                        n2 = allocate_capped(cert_labels, W[idx], rem, "equal")
                    else:
                        n2 = np.zeros(k, dtype=int)
                    patterns[code] = (idx, k, n2, rem)
                idx, k, n2, rem = patterns[code]
                alpha = delta / k
                U2 = np.ones(k, dtype=float)
                has = n2 > 0
                if has.any():
                    bad_rem = D[idx] - X1[r, idx]
                    good_rem = rem - bad_rem
                    x2 = rng.hypergeometric(bad_rem[has], good_rem[has], n2[has])
                    U2[has] = hypergeom_upper(x2, n2[has], rem[has], alpha)
                U = (X1[r, idx] + rem * U2) / W[idx]
                bound = float((W[idx] * U).sum() / W[idx].sum())
                if bound <= budget + 1e-12:
                    kept_weights[r] = float(W[idx].sum())
                    kept_risk[r] = float((W[idx] * tau_eff[idx]).sum() / W[idx].sum())

        certified = kept_weights > 0
        frac = kept_weights / total_weight
        rows.append(
            {
                "labels": m,
                "pilot_labels": pilot_labels,
                "cert_labels": cert_labels,
                "p_certified": float(certified.mean()),
                "p_keep_target": float((frac >= target_fraction - 1e-12).mean()),
                "mean_kept_fraction": float(frac.mean()),
                "mean_kept_fraction_when_certified": float(frac[certified].mean()) if certified.any() else None,
                "mean_risk_when_certified": float(kept_risk[certified].mean()) if certified.any() else None,
                "p_violation": float((certified & (kept_risk > budget + 1e-12)).mean()),
            }
        )
    result = {
        "method": method,
        "budget": float(budget),
        "delta": float(delta),
        "allocation": allocation if method == "certified" else "equal",
        "pilot_fraction": float(pilot_fraction) if method == "twostage" else None,
        "rule": rule,
        "replicates": int(replicates),
        "target_fraction": float(target_fraction),
        "seed": int(seed),
        "strata": [],
        "rows": rows,
    }
    for i, (k, w, t, d) in enumerate(zip(keys, W, tau_eff, D)):
        row = {
            "stratum": stratum_label(k),
            "weight": float(w),
            "assumed_risk": float(t),
            "assumed_wrong": int(d),
        }
        if screen is not None:
            row["n_accepted"] = int(screen.accepted_counts[i])
            row["n_flagged"] = int(screen.flagged_counts[i])
        result["strata"].append(row)
    if screen is not None:
        result["screening"] = screening_block(screen)
    return result


def pilot_assumed_risks(
    corpus: Corpus,
    pilot_labels,
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
) -> np.ndarray:
    """Jeffreys estimates from a pilot audit, with 0.5 for unaudited strata."""
    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None
    counts = audit_counts(corpus, pilot_labels, screen=screen)
    out = np.full(counts.m, 0.5, dtype=float)
    has = counts.n > 0
    out[has] = jeffreys_rate(counts.x[has], counts.n[has])
    return out


def plan_markdown(result: dict) -> str:
    rows = []
    for r in result["rows"]:
        rows.append(
            [
                f"{r['labels']:,}",
                f"{r['pilot_labels']:,}" if result["method"] == "twostage" else "-",
                f"{r['cert_labels']:,}" if result["method"] == "twostage" else "-",
                pct(r["p_certified"], 0),
                pct(r["p_keep_target"], 0),
                pct(r["mean_kept_fraction"], 1),
                pct(r["mean_kept_fraction_when_certified"], 1),
                pct(r["mean_risk_when_certified"], 2),
                pct(r["p_violation"], 1),
            ]
        )
    lines = ["# Audit size plan", ""]
    lines.append(
        f"Method `{result['method']}`, budget {pct(result['budget'], 1)}, confidence "
        f"{pct(1.0 - result['delta'], 0)}, {result['replicates']:,} simulated audits per row, "
        f"target kept share {pct(result['target_fraction'], 0)}. Simulated under the assumed "
        "stratum risks below, rounded to whole wrong traces per stratum and sampled without "
        "replacement. The real audit is what produces a guarantee."
    )
    lines.append("")
    headers = [
        "Labels",
        "Pilot",
        "Cert",
        "P(certified)",
        "P(kept >= target)",
        "E[kept share]",
        "E[kept share when certified]",
        "E[wrong rate when certified]",
        "P(violation)",
    ]
    lines.append(table(headers, rows))
    lines.append("")
    screening = result.get("screening")
    if screening is not None:
        lines.append(
            f"Judge screening: {screening['n_clean']:,} of {screening['n_accepted']:,} accepted "
            f"traces were labeled 1 (clean); {screening['n_flagged']:,} were flagged. Weights "
            "below are judge-clean counts, and kept shares use all accepted traces as the "
            "denominator. No assumption is made about the judge's accuracy."
        )
        lines.append("")
    lines.append("## Assumed stratum risks")
    lines.append("")
    if screening is not None:
        headers = ["Stratum", "Accepted", "Flagged", "Clean weight", "Assumed wrong rate"]
        strata_rows = [
            [
                s["stratum"],
                f"{s.get('n_accepted', 0):,}",
                f"{s.get('n_flagged', 0):,}",
                f"{s['weight']:,.0f}",
                pct(s["assumed_risk"], 2),
            ]
            for s in result["strata"]
        ]
    else:
        headers = ["Stratum", "Weight", "Assumed wrong rate"]
        strata_rows = [
            [s["stratum"], f"{s['weight']:,.0f}", pct(s["assumed_risk"], 2)]
            for s in result["strata"]
        ]
    lines.append(table(headers, strata_rows))
    lines.append("")
    lines.append(
        "P(violation) is the share of simulated audits where a certified non-empty set had a true "
        "wrong rate above the budget. Expect it to sit below delta, not equal to it: exact bounds "
        "are conservative. If the pilot estimates are off, every column shifts; treat this table "
        "as a sample size guide and confirm with the audit itself."
    )
    lines.append("")
    hits = [
        r
        for r in result["rows"]
        if r["p_keep_target"] >= 0.8 - 1e-12
    ]
    if hits:
        best = min(hits, key=lambda r: r["labels"])
        lines.append(
            f"Smallest size in this grid reaching at least 80% probability of keeping "
            f"{pct(result['target_fraction'], 0)} of the pool: {best['labels']:,} labels."
        )
    else:
        lines.append(
            f"No size in this grid reaches an 80% probability of keeping {pct(result['target_fraction'], 0)} "
            "of the pool under these assumptions. Try larger sizes or a larger budget."
        )
    lines.append("")
    return "\n".join(lines)
