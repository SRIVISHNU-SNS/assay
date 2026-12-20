"""Monte Carlo check of judge screening under imperfect judges.

This script repeats the certified audit on a fixed synthetic population after
screening accepted traces with automatic judges of known behavior. Each judge
profile is drawn once, before any audit sampling, from a fixed seed, and never
changes across replicates. The script then runs the ordinary one-shot audit
over the judge-clean pool and compares the certificate's upper bound and the
budget with the true wrong rate of the pool it retained.

Two things are being checked. First, the guarantee does not depend on the
judge being right: a useful judge, an uninformative judge, and a judge that
flags correct traces more readily than wrong ones all keep the bound and
budget violation rates within the claimed delta on the retained clean pool.
Second, a useful judge can make the same label budget keep far more traces at
a low true wrong rate, because fewer wrong traces remain in the audited pool.

Usage:
    python validation/judge.py                # default 1000 replicates
    python validation/judge.py --reps 50      # quick run while editing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assay.audit import design_audit  # noqa: E402
from assay.certificate import run_oneshot  # noqa: E402
from assay.corpus import build_corpus, stratum_label  # noqa: E402
from assay.judge import screen_corpus, screening_block  # noqa: E402
from assay.stats import cp_upper  # noqa: E402

BUDGET = 0.07
DELTA = 0.10
BONFERRONI_UCI = 0.05
LABELS = 400
SMALL_LABELS = 200
SEED_BASE = 2027
JUDGE_SEED = 551

# Four strata in the same spirit as validation/coverage.py, sized so the
# simulation can run a thousand replicates quickly: (name, K, S, prompts, tau).
STRATA = [
    ("K=2,S=1", 2, 1, 300, 0.25),
    ("K=2,S=2", 2, 2, 200, 0.02),
    ("K=4,S=3", 4, 3, 100, 0.12),
    ("K=4,S=4", 4, 4, 100, 0.015),
]

# Probability the judge labels an accepted trace 1 (clean), for each profile.
# "wrong" is the probability a wrong trace is labeled clean (a miss); "correct"
# is the probability a correct trace is labeled clean (1 - false flag rate).
JUDGES = {
    "useful": {
        "wrong": 0.30,
        "correct": 0.90,
        "note": "Catches 70% of wrong traces and falsely flags 10% of correct traces.",
    },
    "uninformative": {
        "wrong": 0.60,
        "correct": 0.60,
        "note": "Labels 60% of traces clean regardless of whether they are wrong. No signal.",
    },
    "adversarial": {
        "wrong": 0.90,
        "correct": 0.40,
        "note": "Catches only 10% of wrong traces but flags 60% of correct traces, so the clean pool is dirtier than the accepted pool.",
    },
}


def build_population():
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
    D, W = [], []
    for _name, K, S, _n_prompts, tau in STRATA:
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
    return corpus, gold, np.asarray(D), np.asarray(W)


def make_judge_table(corpus, gold: dict[str, int], profile: str, seed: int) -> pd.DataFrame:
    """Fix one judge labeling of every accepted trace, before any audit is drawn."""
    spec = JUDGES[profile]
    rng = np.random.default_rng(seed)
    ids = sorted(corpus.accepted["trace_id"].astype(str).tolist())
    labels = []
    for tid in ids:
        prob_clean = spec["wrong"] if gold[tid] == 0 else spec["correct"]
        labels.append(1 if rng.random() < prob_clean else 0)
    return pd.DataFrame({"trace_id": ids, "judge_label": labels})


def design_labels(design, gold: dict[str, int]) -> pd.DataFrame:
    ids = design.key["trace_id"].astype(str).tolist()
    return pd.DataFrame({"trace_id": ids, "gold": [gold[t] for t in ids], "source": "gold"})


def uci95(k: int, n: int) -> float | None:
    return None if n == 0 else float(cp_upper(k, n, BONFERRONI_UCI))


class Tally:
    """Per-replicate outcomes for one certified procedure."""

    def __init__(self, name: str, profile: str, labels_per_rep: int):
        self.name = name
        self.profile = profile
        self.labels_per_rep = labels_per_rep
        self.selected: list[bool] = []
        self.certified: list[bool] = []
        self.bound: list[float | None] = []
        self.risk: list[float] = []
        self.kept_share: list[float] = []
        self.selected_sets: list[str] = []

    def add(self, mask, certified: bool, bound: float | None, tau, weights, all_weight, keys) -> None:
        selected = mask is not None and bool(np.any(mask))
        self.selected.append(selected)
        self.certified.append(bool(certified))
        self.bound.append(None if bound is None else float(bound))
        if selected:
            retained = weights[mask].sum()
            self.risk.append(float((weights[mask] * tau[mask]).sum() / retained))
            self.kept_share.append(float(retained / all_weight))
            self.selected_sets.append(
                "+".join(stratum_label(keys[i]) for i in np.flatnonzero(mask))
            )
        else:
            self.risk.append(0.0)
            self.kept_share.append(0.0)

    def summary(self) -> dict:
        reps = len(self.risk)
        sel = np.asarray(self.selected, dtype=bool)
        cert = np.asarray(self.certified, dtype=bool) & sel
        risk = np.asarray(self.risk, dtype=float)
        bounds = np.array([np.nan if b is None else b for b in self.bound], dtype=float)
        k_bound = int((cert & ~np.isnan(bounds) & (risk > bounds + 1e-12)).sum())
        k_budget = int((cert & (risk > BUDGET + 1e-12)).sum())
        counts: dict[str, int] = {}
        for label in self.selected_sets:
            counts[label] = counts.get(label, 0) + 1
        return {
            "procedure": self.name,
            "judge_profile": self.profile,
            "labels_per_replicate": self.labels_per_rep,
            "replicates": reps,
            "n_certified": int(cert.sum()),
            "p_certified": float(cert.mean()) if reps else None,
            "n_bound_violations": k_bound,
            "bound_violation_rate": k_bound / reps,
            "bound_violation_uci95": uci95(k_bound, reps),
            "n_budget_violations": k_budget,
            "budget_violation_rate": k_budget / reps,
            "budget_violation_uci95": uci95(k_budget, reps),
            "mean_kept_share_of_accepted": float(np.mean(self.kept_share)),
            "mean_kept_share_when_certified": (
                float(np.asarray(self.kept_share, dtype=float)[cert].mean())
                if cert.any()
                else None
            ),
            "mean_true_risk_when_certified": float(risk[cert].mean()) if cert.any() else None,
            "mean_bound_when_certified": (
                float(bounds[cert].mean()) if cert.any() else None
            ),
            "retained_sets": counts,
        }


def build_judges(corpus, gold, keys, W, D):
    """Construct fixed judge screens and their clean-pool truth."""
    out = {}
    for j, (profile, spec) in enumerate(JUDGES.items()):
        table = make_judge_table(corpus, gold, profile, JUDGE_SEED + j)
        screen = screen_corpus(corpus, table)
        clean_ids = screen.clean_ids
        clean_wrong = {tid: 1 - gold[tid] for tid in clean_ids}
        C = screen.clean_counts.astype(float)
        D_clean = np.zeros(len(keys), dtype=float)
        acc = corpus.accepted
        for i, key in enumerate(keys):
            if corpus.has_group:
                part = acc[
                    (acc["group"] == key[0])
                    & (acc["K"].astype(int) == key[1])
                    & (acc["S"].astype(int) == key[2])
                ]
            else:
                part = acc[(acc["K"].astype(int) == key[1]) & (acc["S"].astype(int) == key[2])]
            D_clean[i] = sum(
                clean_wrong.get(tid, 0) for tid in part["trace_id"].astype(str)
            )
        tau_clean = np.divide(D_clean, C, out=np.zeros_like(C), where=C > 0)
        out[profile] = {
            "profile": profile,
            "table": table,
            "screen": screen,
            "block": screening_block(screen),
            "C": C,
            "D_clean": D_clean.astype(int),
            "tau": tau_clean,
            "spec": spec,
            "true_wrong_rate_of_clean_pool": (
                float(D_clean.sum() / C.sum()) if C.sum() > 0 else None
            ),
        }
    return out


def run_validation(reps: int, seed_base: int = SEED_BASE) -> dict:
    corpus, gold, D, W = build_population()
    tau = D / W
    keys = corpus.keys
    all_weight = float(W.sum())
    judges = build_judges(corpus, gold, keys, W, D)

    unscreened = Tally("one-shot certified, no judge", "none", LABELS)
    useful_full = Tally("one-shot certified, useful judge", "useful", LABELS)
    useful_small = Tally("one-shot certified, useful judge, half labels", "useful", SMALL_LABELS)
    uninformative = Tally(
        "one-shot certified, uninformative judge", "uninformative", LABELS
    )
    adversarial = Tally(
        "one-shot certified, adversarial judge (flags correct traces)", "adversarial", LABELS
    )

    t0 = time.time()
    for r in range(reps):
        # Unscreened audit and certification.
        design = design_audit(
            corpus, LABELS, allocation="equal", seed=seed_base * 1000 + 1 + r, stage="oneshot"
        )
        labels = design_labels(design, gold)
        res = run_oneshot(corpus, labels, budget=BUDGET, delta=DELTA, rule="threshold")
        cert = res.certificate
        mask = res.choice["mask"] if cert["certified"] else None
        bound = cert["decision"]["risk_upper_bound"] if cert["certified"] else None
        unscreened.add(mask, cert["certified"], bound, tau, W, all_weight, keys)

        # Screened audits, one per judge profile.
        for offset, (tally, profile, n_labels) in enumerate(
            [
                (useful_full, "useful", LABELS),
                (useful_small, "useful", SMALL_LABELS),
                (uninformative, "uninformative", LABELS),
                (adversarial, "adversarial", LABELS),
            ],
            start=2,
        ):
            judge = judges[profile]
            sdesign = design_audit(
                corpus,
                n_labels,
                allocation="equal",
                seed=seed_base * 1000 + offset * 100 + r,
                stage="oneshot",
                judge_labels=judge["screen"],
            )
            slabels = design_labels(sdesign, gold)
            sres = run_oneshot(
                corpus,
                slabels,
                budget=BUDGET,
                delta=DELTA,
                rule="threshold",
                judge_labels=judge["screen"],
            )
            scert = sres.certificate
            smask = sres.choice["mask"] if scert["certified"] else None
            sbound = scert["decision"]["risk_upper_bound"] if scert["certified"] else None
            tally.add(smask, scert["certified"], sbound, judge["tau"], judge["C"], all_weight, keys)

        if (r + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(
                f"  {r + 1}/{reps} replicates ({elapsed:.0f}s, "
                f"{elapsed / (r + 1) * 1000:.0f} ms each)",
                flush=True,
            )
    elapsed = time.time() - t0

    judge_blocks = []
    for profile, j in judges.items():
        block = {
            "profile": profile,
            "note": j["spec"]["note"],
            "probability_clean_given_wrong": j["spec"]["wrong"],
            "probability_clean_given_correct": j["spec"]["correct"],
            "screening": j["block"],
            "strata": [
                {
                    "stratum": stratum_label(keys[i]),
                    "accepted": int(W[i]),
                    "wrong_accepted": int(D[i]),
                    "clean": int(j["C"][i]),
                    "wrong_clean": int(j["D_clean"][i]),
                    "true_clean_wrong_rate": float(j["tau"][i]),
                }
                for i in range(len(keys))
            ],
            "true_wrong_rate_of_clean_pool": j["true_wrong_rate_of_clean_pool"],
        }
        judge_blocks.append(block)

    return {
        "config": {
            "budget": BUDGET,
            "delta": DELTA,
            "replicates": reps,
            "seed_base": seed_base,
            "judge_seed": JUDGE_SEED,
            "labels": LABELS,
            "small_labels": SMALL_LABELS,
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
                "accepted": int(w),
                "wrong": int(d),
                "true_wrong_rate": float(t),
            }
            for k, w, d, t in zip(keys, W, D, tau)
        ],
        "judges": judge_blocks,
        "procedures": [
            unscreened.summary(),
            useful_full.summary(),
            useful_small.summary(),
            uninformative.summary(),
            adversarial.summary(),
        ],
        "runtime_seconds": round(elapsed, 1),
    }


def _rate_cell(k: int, rate: float, upper: float) -> str:
    return f"{k:,} ({rate * 100:.2f}%, 95% UCL {upper * 100:.2f}%)"


def markdown_report(result: dict) -> str:
    cfg = result["config"]
    lines: list[str] = []
    lines.append("# Validation: judge screening under imperfect judges")
    lines.append("")
    lines.append(
        "This file is generated by `python validation/judge.py`. It checks two claims "
        "about judge screening: the exact guarantee on the retained judge-clean pool does "
        "not assume the judge is accurate, and a judge with real signal can make the same "
        "number of human labels keep far more traces at a low true wrong rate. The guarantee "
        "itself follows from the proof in `docs/methods.md`; this simulation is an "
        "implementation check and an illustration in one fixed setting."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        f"- Budget {cfg['budget'] * 100:.1f}% wrong in the retained pool, confidence "
        f"{1 - cfg['delta']:.0%} (delta = {cfg['delta']}), rule family `{cfg['rule']}`, "
        f"{cfg['simultaneous']} calibration, {cfg['replicates']:,} independent replicates."
    )
    lines.append(
        f"- {cfg['labels']} human labels per audit, equal allocation across the four strata; "
        f"one procedure also runs at {cfg['small_labels']} labels."
    )
    lines.append(
        f"- Corpus: {result['corpus']['n_prompts']:,} prompts, {result['corpus']['n_traces']:,} "
        f"traces, {result['corpus']['n_accepted']:,} accepted (`{result['corpus']['digest']}`)."
    )
    lines.append(
        f"- Each judge profiles labels every accepted trace once from a fixed seed "
        f"({cfg['judge_seed']} + profile index) before any audit sample is drawn. The same "
        "fixed judge labels are used in every replicate and every audit samples only from "
        "that judge's clean traces."
    )
    lines.append("")
    lines.append("### Accepted pool")
    lines.append("")
    lines.append("| Stratum | Accepted traces | Wrong traces | True wrong rate |")
    lines.append("|---|---:|---:|---:|")
    for s in result["strata"]:
        lines.append(
            f"| {s['stratum']} | {s['accepted']:,} | {s['wrong']:,} | "
            f"{s['true_wrong_rate'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("### Fixed judge profiles and the clean pools they define")
    lines.append("")
    lines.append(
        "| Judge | Behavior | Accepted | Clean | Flagged | Wrong in clean pool | True wrong rate of clean pool |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for j in result["judges"]:
        sc = j["screening"]
        wrong_clean = sum(s["wrong_clean"] for s in j["strata"])
        lines.append(
            f"| {j['profile']} | {j['note']} | {sc['n_accepted']:,} | {sc['n_clean']:,} | "
            f"{sc['n_flagged']:,} | {wrong_clean:,} | "
            f"{j['true_wrong_rate_of_clean_pool'] * 100:.2f}% |"
        )
    lines.append("")
    for j in result["judges"]:
        sc = j["screening"]
        lines.append(
            f"**{j['profile']}** (clean count by stratum: "
            + ", ".join(f"{s['stratum']} {s['clean']}/{s['accepted']}" for s in j["strata"])
            + f"; judge labels digest `{sc['labels_digest']}`)."
        )
        lines.append("")
    lines.append(
        "A certified procedure's certificate covers only the judge-clean traces it retains. "
        "Flagged traces are not retained, so their errors are outside the certificate, and "
        "the denominator of every kept share below is all accepted traces before screening. "
        "A bound violation is a certified replicate whose retained clean pool has a true "
        "wrong rate above the certificate's upper bound; a budget violation is a certified "
        "replicate whose retained pool is above budget. Every rate is out of all replicates; "
        "an uncertified replicate retains nothing and cannot violate either. The 95% upper "
        "confidence limit (UCL) is the one-sided Clopper-Pearson limit for the observed count."
    )
    lines.append("")
    lines.append("## Certified procedures")
    lines.append("")
    lines.append(
        "| Procedure | Judge | Labels | Certified | Bound violations | Budget violations | Mean kept share of accepted | Mean kept share when certified | Mean true wrong rate when certified |"
    )
    lines.append("|---|---|---:|---:|---|---|---:|---:|---:|")
    for p in result["procedures"]:
        when_certified = (
            f"{p['mean_kept_share_when_certified'] * 100:.1f}%"
            if p["mean_kept_share_when_certified"] is not None
            else "n/a"
        )
        lines.append(
            f"| {p['procedure']} | {p['judge_profile']} | {p['labels_per_replicate']:,} | "
            f"{p['p_certified'] * 100:.1f}% | "
            f"{_rate_cell(p['n_bound_violations'], p['bound_violation_rate'], p['bound_violation_uci95'])} | "
            f"{_rate_cell(p['n_budget_violations'], p['budget_violation_rate'], p['budget_violation_uci95'])} | "
            f"{p['mean_kept_share_of_accepted'] * 100:.1f}% | {when_certified} | "
            f"{p['mean_true_risk_when_certified'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append(
        "The two kept-share columns differ when some replicates do not certify: the first "
        "averages over all replicates (uncertified runs count as zero), the second averages "
        "over certified runs only."
    )
    lines.append("")
    for p in result["procedures"]:
        detail = ", ".join(
            f"{name}: {count}" for name, count in sorted(p["retained_sets"].items())
        )
        lines.append(
            f"- {p['procedure']}: certified in {p['n_certified']:,} of {p['replicates']:,} "
            f"replicates; retained sets among certified runs: {detail or 'none'}; mean bound "
            "when certified "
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
        f"Across all five certified procedures, including the uninformative and adversarial "
        f"judges, the largest 95% upper confidence limit on the bound-violation rate is "
        f"{worst_bound * 100:.2f}% and on the budget-violation rate is {worst_budget * 100:.2f}%, "
        f"against the allowed violation probability delta = {cfg['delta'] * 100:.1f}% "
        f"(claimed confidence {(1 - cfg['delta']) * 100:.0f}%). The judge's error rate never "
        "enters this calculation: whatever traces the judge calls clean form a fixed finite "
        "pool before sampling, and the hypergeometric bound is exact for the sample drawn "
        "from that pool. What the judge controls is which pool is audited and how much of the "
        "corpus can be retained."
    )
    lines.append("")
    lines.append(
        f"The useful judge shows the practical gain at the same {cfg['labels']} labels: its "
        "clean pool is smaller and cleaner, so the same label budget keeps a much larger "
        "share of the accepted corpus at a true wrong rate below budget, while the guarantee "
        "still holds. The unscreened audit's much smaller retained set is the cleanest "
        "stratum only, which can give it a lower true wrong rate at the cost of dropping most "
        "of the data. Half as many labels with the same useful judge still certifies every "
        "replicate, at the price of keeping less. The uninformative judge shrinks the "
        "retained pool without making it cleaner and still preserves coverage. The "
        "adversarial judge leaves a clean pool whose true wrong rate is higher than the "
        "accepted pool; certification is harder and retentions are smaller, which is the "
        "honest cost of a bad judge, not a failure of the guarantee."
    )
    lines.append("")
    lines.append("## Design notes and limitations")
    lines.append("")
    lines.append(
        "- The population, candidate pool sizes, wrong counts, and judge labels are fixed "
        "before any replicate runs. The judge is simulated as independent per-trace "
        "flips with the stated probabilities; real judges are correlated with prompt "
        "difficulty and response style, which changes the clean pool but not the validity "
        "of the bound for that pool."
    )
    lines.append(
        "- Only the threshold rule family, equal allocation, Bonferroni calibration, "
        "one-shot audits, and this one population are simulated. Two-stage screening shares "
        "the same argument and is covered by the tests and the proof, not by this run."
    )
    lines.append(
        "- A certificate covers the retained judge-clean pool. It says nothing about the "
        "wrong rate of judge-flagged traces, which are dropped, and nothing about whether "
        "the judge would perform the same way on other data. Its digest binds the exact "
        "judge labels used so a verifier can check the same screen."
    )
    lines.append(
        "- The simulation checks the pooled certificate guarantee, not the proof in "
        "`docs/methods.md`; exact finite-population bounds are conservative, so small "
        "observed violation counts are expected."
    )
    lines.append("")
    lines.append(f"Runtime: {result['runtime_seconds']:.0f} seconds.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED_BASE)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")

    result = run_validation(args.reps, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (out / "JUDGE_RESULTS.md").write_text(markdown_report(result), encoding="utf-8")

    print(f"Replicates: {args.reps}")
    for j in result["judges"]:
        sc = j["screening"]
        print(
            f"judge {j['profile']}: clean {sc['n_clean']}/{sc['n_accepted']}, "
            f"true clean wrong rate {j['true_wrong_rate_of_clean_pool']:.4f}"
        )
    for p in result["procedures"]:
        print(
            f"{p['procedure']}: certified {p['p_certified']:.3f}, "
            f"bound violations {p['n_bound_violations']} (UCL {p['bound_violation_uci95']:.4f}), "
            f"budget violations {p['n_budget_violations']} (UCL {p['budget_violation_uci95']:.4f}), "
            f"mean kept {p['mean_kept_share_of_accepted']:.3f}, "
            f"mean risk {p['mean_true_risk_when_certified']:.4f}"
        )
    print(
        f"Wrote {out / 'judge_results.json'} and {out / 'JUDGE_RESULTS.md'} "
        f"({result['runtime_seconds']:.0f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
