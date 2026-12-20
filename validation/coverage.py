"""Monte Carlo check of Assay's certified rules on a fixed finite population.

The script builds a synthetic corpus with known gold labels, then repeats the
whole audit procedure: draw a blinded design with `design_audit`, label the
sampled traces from the known gold, run `run_oneshot` / `run_twostage`, and
compare the certificate's upper bound with the true wrong rate of the pool it
retained. Because the labels are generated from the fixed population, the true
wrong rate of every candidate pool is known exactly.

It writes a machine readable `results.json` and a short `RESULTS.md`.

Usage:
    python validation/coverage.py                # default 3000 replicates
    python validation/coverage.py --reps 200     # quick run while editing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assay.audit import design_audit  # noqa: E402
from assay.certificate import run_oneshot, run_twostage  # noqa: E402
from assay.certify import audit_counts, choose_rule, plugin_scores  # noqa: E402
from assay.corpus import build_corpus, stratum_label  # noqa: E402
from assay.stats import cp_upper, hypergeom_upper  # noqa: E402

BUDGET = 0.07
DELTA = 0.10
BONFERRONI_UCI = 0.05
ONESHOT_LABELS = 800
PILOT_LABELS = 150
CERT_LABELS = 600
SEED_BASE = 2026

# Stratum, number of K-trace prompts, and true wrong rate per accepted trace.
# K=4,S=3 prompts contribute three accepted traces each, so 333 prompts give a
# stratum of 999 traces (close to the nominal 1000 for that stratum).
STRATA = [
    ("K=2,S=1", 2, 1, 1000, 0.25),
    ("K=2,S=2", 2, 2, 1000, 0.02),
    ("K=4,S=3", 4, 3, 333, 0.12),
    ("K=4,S=4", 4, 4, 500, 0.015),
]


def build_population():
    """Return corpus, gold assignment, and per-stratum truth."""
    rows = []
    for _name, K, S, n_prompts, _tau in STRATA:
        prefix = f"K{K}S{S}"
        for i in range(n_prompts):
            pid = f"{prefix}_{i:05d}"
            for j in range(K):
                rows.append(
                    {
                        "trace_id": f"{pid}#{j}",
                        "prompt_id": pid,
                        "verdict": j < S,
                    }
                )
    corpus = build_corpus(pd.DataFrame(rows))
    acc = corpus.accepted
    gold: dict[str, int] = {}
    D = []
    W = []
    for (_name, K, S, _n_prompts, tau) in STRATA:
        ids = (
            acc.loc[(acc["K"] == K) & (acc["S"] == S), "trace_id"]
            .astype(str)
            .sort_values()
            .tolist()
        )
        w = len(ids)
        d = int(round(tau * w))
        for j, tid in enumerate(ids):
            gold[tid] = 0 if j < d else 1
        D.append(d)
        W.append(w)
    D_arr = np.asarray(D)
    W_arr = np.asarray(W)
    return corpus, gold, D_arr, W_arr


def design_labels(design, gold: dict[str, int], source: str) -> pd.DataFrame:
    """Resolve a blinded design against the gold table (as a rater would)."""
    ids = design.key["trace_id"].astype(str).tolist()
    return pd.DataFrame(
        {"trace_id": ids, "gold": [gold[t] for t in ids], "source": source}
    )


def pool_risk(mask, tau: np.ndarray, W: np.ndarray) -> float:
    """True wrong rate of a retained set of strata."""
    if mask is None or not np.any(mask):
        return 0.0
    return float((W[mask] * tau[mask]).sum() / W[mask].sum())


def uci95(k: int, n: int) -> float | None:
    """One-sided 95% Clopper-Pearson upper confidence limit for k / n."""
    if n == 0:
        return None
    return float(cp_upper(k, n, BONFERRONI_UCI))


class Tally:
    """Per-replicate outcomes for one procedure."""

    def __init__(self, name: str, labels_per_rep: int, has_bound: bool, note: str = ""):
        self.name = name
        self.labels_per_rep = labels_per_rep
        self.has_bound = has_bound
        self.note = note
        self.selected: list[bool] = []
        self.certified: list[bool] = []
        self.bound: list[float | None] = []
        self.risk: list[float] = []
        self.mask_keys: list[tuple[int, ...] | None] = []

    def add(self, mask, certified: bool, bound: float | None, tau, W) -> None:
        selected = mask is not None and bool(np.any(mask))
        self.selected.append(selected)
        self.certified.append(bool(certified))
        self.bound.append(None if bound is None else float(bound))
        self.risk.append(pool_risk(mask, tau, W) if selected else 0.0)
        self.mask_keys.append(
            tuple(int(i) for i in np.flatnonzero(mask)) if selected else None
        )

    def summary(self, tau: np.ndarray, W: np.ndarray, budget: float, keys) -> dict:
        reps = len(self.risk)
        sel = np.asarray(self.selected, dtype=bool)
        cert = np.asarray(self.certified, dtype=bool) & sel
        risk = np.asarray(self.risk, dtype=float)
        bounds = np.array([np.nan if b is None else b for b in self.bound], dtype=float)

        if self.has_bound:
            bound_viol = cert & (risk > bounds + 1e-12)
            k_bound = int(bound_viol.sum())
            bound_rate = k_bound / reps if reps else None
        else:
            # No bound is claimed; count how often the point estimate alone sits
            # below the true wrong rate of the selected pool.
            k_bound = None
            bound_rate = None
            est_viol = cert & ~np.isnan(bounds) & (risk > bounds + 1e-12)
            k_est = int(est_viol.sum())

        budget_viol = cert & (risk > budget + 1e-12)
        k_budget = int(budget_viol.sum())
        selected_masks = [m for m in self.mask_keys if m is not None]
        mask_counts: dict[str, int] = {}
        for m in selected_masks:
            label = "+".join(stratum_label(keys[i]) for i in m)
            mask_counts[label] = mask_counts.get(label, 0) + 1

        out = {
            "procedure": self.name,
            "note": self.note,
            "labels_per_replicate": self.labels_per_rep,
            "replicates": reps,
            "has_bound": self.has_bound,
            "n_certified": int(cert.sum()),
            "p_certified": float(cert.mean()) if reps else None,
            "n_bound_violations": k_bound,
            "bound_violation_rate": bound_rate,
            "bound_violation_uci95": uci95(k_bound, reps) if k_bound is not None else None,
            "n_budget_violations": k_budget,
            "budget_violation_rate": k_budget / reps if reps else None,
            "budget_violation_uci95": uci95(k_budget, reps),
            "mean_retained_fraction": float(
                np.mean([_mask_weight(m, W) for m in self.mask_keys]) / float(W.sum())
            ),
            "mean_true_risk_when_certified": (
                float(risk[cert].mean()) if cert.any() else None
            ),
            "mean_bound_when_certified": (
                float(bounds[cert].mean()) if self.has_bound and cert.any() else None
            ),
            "retained_sets": mask_counts,
        }
        if self.has_bound:
            out["coverage_when_certified"] = (
                1.0 - k_bound / int(cert.sum()) if cert.any() else None
            )
            out["estimate_below_truth_count"] = None
            out["estimate_below_truth_rate"] = None
            out["estimate_below_truth_uci95"] = None
        else:
            out["coverage_when_certified"] = None
            out["estimate_below_truth_count"] = k_est
            out["estimate_below_truth_rate"] = k_est / reps if reps else None
            out["estimate_below_truth_uci95"] = uci95(k_est, reps)
        return out


def _mask_weight(mask, W: np.ndarray) -> float:
    if mask is None:
        return 0.0
    return float(W[list(mask)].sum())


def run_validation(reps: int, seed_base: int = SEED_BASE) -> dict:
    corpus, gold, D, W = build_population()
    tau = D / W
    keys = corpus.keys

    oneshot = Tally("one-shot certified", ONESHOT_LABELS, has_bound=True)
    plugin = Tally(
        "one-shot plugin (no bound)",
        ONESHOT_LABELS,
        has_bound=False,
        note="Rule chosen on Jeffreys point estimates; no risk guarantee is claimed.",
    )
    twostage = Tally("two-stage certified", PILOT_LABELS + CERT_LABELS, has_bound=True)

    t0 = time.time()
    for r in range(reps):
        # ---- one audit, used for both the certified rule and the plugin rule
        design = design_audit(
            corpus,
            ONESHOT_LABELS,
            allocation="equal",
            seed=seed_base * 1000 + 1 + r,
            stage="oneshot",
        )
        labels = design_labels(design, gold, "gold")

        res = run_oneshot(
            corpus,
            labels,
            budget=BUDGET,
            delta=DELTA,
            rule="threshold",
            method="certified",
        )
        cert = res.certificate
        mask = res.choice["mask"] if cert["certified"] else None
        bound = cert["decision"]["risk_upper_bound"] if cert["certified"] else None
        oneshot.add(mask, cert["certified"], bound, tau, W)

        pres = run_oneshot(
            corpus,
            labels,
            budget=BUDGET,
            delta=DELTA,
            rule="threshold",
            method="plugin",
        )
        pmask = pres.choice["mask"] if pres.choice["chosen"] is not None else None
        # The plugin run has no bound; its point estimate stands in for one to
        # show how often a point estimate alone sits below the true wrong rate.
        pest = float(pres.choice["risk_score"]) if pmask is not None else None
        plugin.add(pmask, pmask is not None, pest, tau, W)

        # ---- pilot, then a fresh certification sample from the remaining traces
        pilot_design = design_audit(
            corpus,
            PILOT_LABELS,
            allocation="equal",
            seed=seed_base * 1000 + 2 + r,
            stage="pilot",
        )
        pilot_labels = design_labels(pilot_design, gold, "pilot")
        pilot_counts = audit_counts(corpus, pilot_labels)
        pilot_choice = choose_rule(
            pilot_counts, plugin_scores(pilot_counts), BUDGET, "threshold"
        )
        pilot_mask = pilot_choice["mask"] if pilot_choice["chosen"] is not None else None
        target_keys = (
            [keys[i] for i in np.flatnonzero(pilot_mask)] if pilot_mask is not None else []
        )
        cert_design = design_audit(
            corpus,
            CERT_LABELS,
            allocation="equal",
            seed=seed_base * 1000 + 3 + r,
            stage="certification",
            target_keys=target_keys if target_keys else None,
            exclude_trace_ids=set(pilot_labels["trace_id"]),
        )
        cert_labels = design_labels(cert_design, gold, "certification")
        res2 = run_twostage(
            corpus,
            pilot_labels,
            cert_labels,
            budget=BUDGET,
            delta=DELTA,
            rule="threshold",
        )
        cert2 = res2.certificate
        mask2 = pilot_mask if cert2["certified"] else None
        bound2 = cert2["decision"]["risk_upper_bound"] if cert2["certified"] else None
        twostage.add(mask2, cert2["certified"], bound2, tau, W)

        if (r + 1) % 250 == 0:
            elapsed = time.time() - t0
            print(
                f"  {r + 1}/{reps} replicates ({elapsed:.0f}s, "
                f"{elapsed / (r + 1) * 1000:.0f} ms each)",
                flush=True,
            )
    elapsed = time.time() - t0

    # ---- true wrong rates of the nested threshold pools
    S_values = np.array([int(k[2]) for k in keys])
    pools = []
    for s0 in sorted(set(S_values.tolist())):
        mask = S_values >= s0
        pools.append(
            {
                "rule": f"S>={s0}",
                "strata": [stratum_label(keys[i]) for i in np.flatnonzero(mask)],
                "weight": int(W[mask].sum()),
                "wrong": int(D[mask].sum()),
                "true_wrong_rate": float(D[mask].sum() / W[mask].sum()),
                "within_budget": bool(D[mask].sum() / W[mask].sum() <= BUDGET + 1e-12),
            }
        )

    # ---- why the exact bound is used: binomial counterexample
    cw, cd, cn, calpha = 29, 28, 3, 0.1
    ctau = cd / cw
    xs = np.arange(cn + 1)
    cp = cp_upper(xs, np.full(cn + 1, cn), calpha)
    hyper = hypergeom_upper(xs, cn, cw, calpha)
    pmf_arr = hypergeom.pmf(xs, cw, cd, cn)
    counterexample = {
        "W": cw,
        "D": cd,
        "n": cn,
        "alpha": calpha,
        "true_wrong_rate": ctau,
        "binomial_limit_observed_x2": float(cp[2]),
        "binomial_failure_probability": float(pmf_arr[cp < ctau - 1e-12].sum()),
        "hypergeom_limit_observed_x2": float(hyper[2]),
        "hypergeom_failure_probability": float(pmf_arr[hyper < ctau - 1e-12].sum()),
    }

    return {
        "config": {
            "budget": BUDGET,
            "delta": DELTA,
            "replicates": reps,
            "seed_base": seed_base,
            "oneshot_labels": ONESHOT_LABELS,
            "pilot_labels": PILOT_LABELS,
            "cert_labels": CERT_LABELS,
            "allocation": "equal",
            "rule": "threshold",
            "simultaneous": "bonferroni",
            "uci_confidence": 1.0 - BONFERRONI_UCI,
        },
        "corpus": {
            "n_prompts": corpus.n_prompts,
            "n_traces": corpus.n_traces,
            "n_accepted": corpus.n_accepted,
            "digest": corpus.digest,
        },
        "strata": [
            {
                "stratum": stratum_label(k),
                "weight": int(w),
                "wrong": int(d),
                "true_wrong_rate": float(t),
            }
            for k, w, d, t in zip(keys, W, D, tau)
        ],
        "candidate_pools": pools,
        "procedures": [
            oneshot.summary(tau, W, BUDGET, keys),
            twostage.summary(tau, W, BUDGET, keys),
        ],
        "plugin_comparator": plugin.summary(tau, W, BUDGET, keys),
        "counterexample": counterexample,
        "runtime_seconds": round(elapsed, 1),
    }


def _rate_cell(k: int, rate: float, upper: float) -> str:
    return f"{k:,} ({rate * 100:.2f}%, 95% UCL {upper * 100:.2f}%)"


def markdown_report(result: dict) -> str:
    cfg = result["config"]
    lines: list[str] = []
    lines.append("# Validation: coverage of Assay's certified rules")
    lines.append("")
    lines.append(
        "This file is generated by `python validation/coverage.py`. It reports a Monte Carlo "
        "check of the certified one-shot and two-stage rules on a fixed finite population "
        "whose gold labels are known. The statistical guarantee is a theorem about the "
        "sampling design (see `docs/methods.md`); the simulation is a check on the "
        "implementation and an illustration of how conservative the bounds are in one "
        "concrete setting."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        f"- Budget {cfg['budget'] * 100:.1f}% wrong in the retained pool, confidence "
        f"{1 - cfg['delta']:.0%} (delta = {cfg['delta']}), rule family `{cfg['rule']}`, "
        f"{cfg['simultaneous']} calibration."
    )
    lines.append(
        f"- {cfg['replicates']:,} independent replicates; fresh random seeds for every design."
    )
    lines.append(
        f"- One-shot audit: {cfg['oneshot_labels']} labels, equal allocation across the "
        f"four strata ({cfg['oneshot_labels'] // 4} per stratum)."
    )
    lines.append(
        f"- Two-stage audit: {cfg['pilot_labels']} pilot labels (equal allocation), then "
        f"{cfg['cert_labels']} certification labels drawn without replacement from the "
        "remaining traces of the strata kept by the pilot rule."
    )
    lines.append(
        f"- Corpus: {result['corpus']['n_prompts']:,} prompts, {result['corpus']['n_traces']:,} "
        f"traces, {result['corpus']['n_accepted']:,} accepted (`{result['corpus']['digest']}`)."
    )
    lines.append("")
    lines.append("### Fixed population")
    lines.append("")
    lines.append(
        "| Stratum | Accepted traces W | Wrong traces D | True wrong rate |"
    )
    lines.append("|---|---:|---:|---:|")
    for s in result["strata"]:
        lines.append(
            f"| {s['stratum']} | {s['weight']:,} | {s['wrong']:,} | "
            f"{s['true_wrong_rate'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("### True wrong rate of each candidate threshold pool")
    lines.append("")
    lines.append("| Rule | Strata | Accepted traces | Wrong traces | True wrong rate | Within budget |")
    lines.append("|---|---|---:|---:|---:|---|")
    for p in result["candidate_pools"]:
        lines.append(
            f"| keep {p['rule']} | {', '.join(p['strata'])} | {p['weight']:,} | "
            f"{p['wrong']:,} | {p['true_wrong_rate'] * 100:.2f}% | "
            f"{'yes' if p['within_budget'] else 'no'} |"
        )
    lines.append("")
    lines.append(
        "The one-shot and two-stage audits are certified procedures. A replicate where the "
        "rule does not certify retains nothing and cannot violate the bound, so every rate "
        "below is out of all replicates. A bound violation is a certified replicate whose "
        "retained pool has a true wrong rate above the certificate's upper bound; a budget "
        "violation is a certified replicate whose retained pool has a true wrong rate above "
        "the budget. The 95% upper confidence limit (UCL) is the one-sided Clopper-Pearson "
        "limit for the observed violation count."
    )
    lines.append("")
    lines.append("## Certified procedures")
    lines.append("")
    lines.append(
        "| Procedure | Labels per replicate | Certified | Bound violations out of replicates | "
        "Budget violations out of replicates | Mean kept share | Mean true wrong rate when certified |"
    )
    lines.append("|---|---:|---:|---|---|---:|---:|")
    for p in result["procedures"]:
        lines.append(
            f"| {p['procedure']} | {p['labels_per_replicate']:,} | {p['p_certified'] * 100:.1f}% | "
            f"{_rate_cell(p['n_bound_violations'], p['bound_violation_rate'], p['bound_violation_uci95'])} | "
            f"{_rate_cell(p['n_budget_violations'], p['budget_violation_rate'], p['budget_violation_uci95'])} | "
            f"{p['mean_retained_fraction'] * 100:.1f}% | "
            f"{p['mean_true_risk_when_certified'] * 100:.2f}% |"
        )
    lines.append("")
    for p in result["procedures"]:
        detail = ", ".join(
            f"{name}: {count}" for name, count in sorted(p["retained_sets"].items())
        )
        lines.append(
            f"- {p['procedure']}: certified in {p['n_certified']:,} of {p['replicates']:,} "
            f"replicates; retained sets among certified runs: {detail or 'none'}; mean bound "
            f"when certified "
            + (
                f"{p['mean_bound_when_certified'] * 100:.2f}%."
                if p["mean_bound_when_certified"] is not None
                else "n/a."
            )
        )
    lines.append("")
    worst_bound = max(p["bound_violation_uci95"] for p in result["procedures"])
    worst_budget = max(p["budget_violation_uci95"] for p in result["procedures"])
    lines.append(
        f"Every certified procedure's 95% upper confidence limit on the bound-violation rate "
        f"is at most {worst_bound * 100:.2f}%, against the allowed violation probability "
        f"delta = {cfg['delta'] * 100:.1f}% (claimed confidence {(1 - cfg['delta']) * 100:.0f}%); "
        f"the largest UCL for budget violations is {worst_budget * 100:.2f}%. Both are the "
        "guarantee a reader should check. With the bounds this conservative the observed "
        "counts are small, so the simulation confirms the implementation is consistent with "
        "the guarantee rather than sharpening it; the proof is what makes the guarantee hold "
        "for every corpus."
    )
    lines.append("")
    lines.append("## Plugin comparator (no guarantee)")
    lines.append("")
    p = result["plugin_comparator"]
    lines.append(
        "The plugin rule picks the largest threshold candidate whose weighted Jeffreys "
        "estimate is within budget. It claims no upper bound, and the table reports how "
        "often its selected pool is actually above budget and how often the true wrong rate "
        "sits above the point estimate. The point-estimate column is not a certificate; it "
        "just shows that treating an estimate as a bound fails at a rate near a coin flip."
    )
    lines.append("")
    lines.append("| Procedure | Labels per replicate | Selected | True wrong rate > budget | True wrong rate > point estimate | Mean kept share | Mean true wrong rate when selected |")
    lines.append("|---|---:|---:|---|---|---:|---:|")
    lines.append(
        f"| {p['procedure']} | {p['labels_per_replicate']:,} | {p['p_certified'] * 100:.1f}% | "
        f"{_rate_cell(p['n_budget_violations'], p['budget_violation_rate'], p['budget_violation_uci95'])} | "
        f"{_rate_cell(p['estimate_below_truth_count'], p['estimate_below_truth_rate'], p['estimate_below_truth_uci95'])} | "
        f"{p['mean_retained_fraction'] * 100:.1f}% | "
        f"{p['mean_true_risk_when_certified'] * 100:.2f}% |"
    )
    lines.append("")
    if p["budget_violation_rate"] > cfg["delta"]:
        budget_text = (
            f"reaches {p['budget_violation_rate'] * 100:.1f}% here, above delta = "
            f"{cfg['delta'] * 100:.1f}%"
        )
    else:
        budget_text = (
            f"sits at {p['budget_violation_rate'] * 100:.1f}% in this run, but nothing in the "
            f"method keeps it below delta = {cfg['delta'] * 100:.1f}%"
        )
    lines.append(
        "The plugin rule's budget-violation rate is not controlled by delta and "
        f"{budget_text}: the rule keeps the whole pool whenever a noisy sample makes the pool "
        "estimate look cheap enough, and the whole pool's true wrong rate is above budget. "
        "This is the failure mode the certified rules are built to avoid: selecting on the "
        "same labels that are used to judge the selection."
    )
    lines.append("")
    lines.append("## Why the exact hypergeometric bound is used")
    lines.append("")
    lines.append(
        "Within a stratum of W accepted traces with D wrong, a simple random sample of n "
        "traces has X ~ Hypergeometric(W, D, n) wrong. The upper limit reported by "
        "`hypergeom_upper(x, n, W, alpha)` is d_max / W, where d_max is the largest D with "
        "P(X <= x | D) > alpha. For fixed D, the event that the limit falls below D / W is "
        "exactly {cdf(X | D) <= alpha}; since the hypergeometric cdf is nondecreasing in the "
        "observed x, that event is an initial segment of the support whose probability is "
        "its cdf at the cutoff, at most alpha. Coverage therefore holds for every W, D, n, "
        "and alpha, with no large-stratum approximation."
    )
    lines.append("")
    c = result["counterexample"]
    lines.append(
        "The binomial Clopper-Pearson limit does not have this property when the sample is "
        "drawn without replacement from a finite population. Counterexample: W = "
        f"{c['W']}, D = {c['D']} wrong (true rate {c['true_wrong_rate']:.6f}), audit n = "
        f"{c['n']}, alpha = {c['alpha']}. If the audit sees x = 2 wrong traces, the binomial "
        f"limit is {c['binomial_limit_observed_x2']:.6f}, which lies just below the true "
        f"rate, so its coverage at that D is only {1 - c['binomial_failure_probability']:.4f} "
        f"(failure probability {c['binomial_failure_probability']:.4f} > alpha). The "
        f"hypergeometric limit is {c['hypergeom_limit_observed_x2']:.6f} = D / W and its "
        f"failure probability there is {c['hypergeom_failure_probability']:.4f} <= alpha. "
        "Failures of the binomial limit cluster where the true rate is near 1 and the "
        "sample is small, which is exactly where a conservative guarantee must not slip."
    )
    lines.append("")
    lines.append("## Design notes and limitations")
    lines.append("")
    lines.append(
        "- The population is synthetic and fixed before sampling; the wrong traces in each "
        "stratum are fixed in advance and independent of which traces the design draws."
    )
    lines.append(
        "- Only the threshold rule family, equal allocation, Bonferroni calibration, and this "
        "one configuration of stratum sizes and wrong rates are simulated. Ranked rules and "
        "other allocations share the same simultaneous-bound argument but are not exercised here."
    )
    lines.append(
        "- The simulation checks the pooled certificate guarantee (the wrong rate of the "
        "retained pool against its upper bound). It does not replace the proof in "
        "`docs/methods.md`, and a small observed violation count is expected because exact "
        "bounds are conservative, especially when several strata are pooled."
    )
    lines.append(
        "- Replicates are independent because each design uses its own random seed; labels "
        "are assigned from the fixed gold table, so there is no rater noise in this check."
    )
    lines.append("")
    lines.append(f"Runtime: {result['runtime_seconds']:.0f} seconds.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=SEED_BASE)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")

    result = run_validation(args.reps, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "RESULTS.md").write_text(markdown_report(result), encoding="utf-8")

    print(f"Replicates: {args.reps}")
    for p in result["procedures"]:
        print(
            f"{p['procedure']}: certified {p['p_certified']:.3f}, "
            f"bound violations {p['n_bound_violations']} (UCL {p['bound_violation_uci95']:.4f}), "
            f"budget violations {p['n_budget_violations']} (UCL {p['budget_violation_uci95']:.4f}), "
            f"mean kept {p['mean_retained_fraction']:.3f}"
        )
    p = result["plugin_comparator"]
    print(
        f"{p['procedure']}: selected {p['p_certified']:.3f}, "
        f"budget violations {p['n_budget_violations']} ({p['budget_violation_rate']:.4f}), "
        f"estimate below truth {p['estimate_below_truth_count']} "
        f"({p['estimate_below_truth_rate']:.4f})"
    )
    print(f"Wrote {out / 'results.json'} and {out / 'RESULTS.md'} ({result['runtime_seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
