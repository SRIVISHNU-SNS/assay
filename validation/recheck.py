"""Monte Carlo check of label-error protected certificates.

The script builds a fixed finite population with known true gold labels and a
fixed table of noisy audit labels, then repeats the one-shot certified
procedure with and without an independent recheck sample. It reports how often
a certificate that claims a bound ends up below the true wrong rate of the
pool it retained, for two settings:

- ``label_errors``: the audit labels contain false-correct and false-wrong
  errors in every stratum. A plain audit can be fooled; the recheck-augmented
  audit spends part of delta on exact bounds for the number of mislabeled audit
  labels.
- ``gold_labels``: every audit label is correct. Both methods should cover at
  least 1 - delta, and the recheck bound is expected to be wider and certify
  less often because delta is split.

The script is evidence about the implementation on one finite population, not
a replacement for the proof in docs/methods.md.

Usage:
    python validation/recheck.py                # default 500 replicates
    python validation/recheck.py --reps 100     # quick run while editing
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

from assay.audit import allocate_capped, design_audit  # noqa: E402
from assay.certificate import run_oneshot  # noqa: E402
from assay.corpus import build_corpus  # noqa: E402

BUDGET = 0.20
DELTA = 0.10
RECHECK_SHARE = 0.50
AUDIT_LABELS = 180
RECHECK_LABELS = 90
SEED_BASE = 2026

# (K, S, number of prompts, true wrong rate, audit label error rate)
STRATA = [
    (2, 1, 60, 0.15, 0.10),
    (2, 2, 80, 0.03, 0.04),
    (4, 3, 40, 0.10, 0.07),
]


def build_population():
    """Return corpus, true gold, noisy audit labels, and per-stratum truth."""
    rows = []
    for K, S, n_prompts, _tau, _err in STRATA:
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
    true_gold: dict[str, int] = {}
    true_wrong_by_key: dict[tuple, int] = {}
    weights_by_key: dict[tuple, int] = {}
    noisy_gold: dict[str, int] = {}

    keys = corpus.keys
    for index, (K, S, _n_prompts, tau, err) in enumerate(STRATA):
        key = keys[index]
        ids = sorted(
            acc.loc[(acc["K"] == K) & (acc["S"] == S), "trace_id"].astype(str).tolist()
        )
        W = len(ids)
        n_wrong = int(round(W * tau))
        weights_by_key[key] = W
        true_wrong_by_key[key] = n_wrong
        for i, tid in enumerate(ids):
            true_gold[tid] = 0 if i < n_wrong else 1
            noisy_gold[tid] = true_gold[tid]
        false_correct = min(n_wrong, int(round(W * err * 0.8)))  # truly wrong labeled 1
        false_wrong = min(W - n_wrong, int(round(W * err * 0.2)))  # truly correct labeled 0
        for tid in ids[:false_correct]:
            noisy_gold[tid] = 1
        for tid in ids[n_wrong : n_wrong + false_wrong]:
            noisy_gold[tid] = 0
    return corpus, true_gold, noisy_gold, weights_by_key, true_wrong_by_key


def _recheck_labels(audit_labels: pd.DataFrame, strata: pd.Series, true_gold, rng):
    """Draw a proportional SRSWOR recheck sample within the audit strata."""
    frame = audit_labels.copy()
    frame["stratum"] = strata.reset_index(drop=True).astype(str)
    counts = frame["stratum"].value_counts()
    names = sorted(counts.index.tolist())
    weights = np.array([counts[name] for name in names], dtype=float)
    caps = weights.astype(int)
    alloc = allocate_capped(RECHECK_LABELS, weights, caps, "proportional")
    chosen: list[str] = []
    for name, m in zip(names, alloc):
        pool = frame.loc[frame["stratum"] == name, "trace_id"].astype(str).tolist()
        if int(m) == 0:
            continue
        picked = rng.choice(len(pool), size=int(m), replace=False)
        chosen.extend(pool[int(i)] for i in np.sort(picked))
    return pd.DataFrame(
        {"trace_id": chosen, "gold": [true_gold[tid] for tid in chosen]}
    )


def _retained_true_rate(cert, weights_by_key, true_wrong_by_key):
    decision = cert["decision"]
    total_weight = 0
    total_wrong = 0
    for raw in decision["retained_strata"]:
        key = (raw.get("group"), int(raw["K"]), int(raw["S"]))
        total_weight += weights_by_key[key]
        total_wrong += true_wrong_by_key[key]
    return total_wrong / total_weight if total_weight else 0.0


def run_scenario(name: str, reps: int):
    corpus, true_gold, noisy_gold, weights_by_key, true_wrong_by_key = build_population()
    audit_gold = true_gold if name == "gold_labels" else noisy_gold
    outcomes = {
        "plain": {"certified": 0, "violations": 0, "bounds": [], "fraction_retained": []},
        "recheck": {"certified": 0, "violations": 0, "bounds": [], "fraction_retained": []},
    }
    for rep in range(reps):
        seed = SEED_BASE + rep
        design = design_audit(corpus, AUDIT_LABELS, allocation="proportional", seed=seed)
        key = design.key
        audit_labels = pd.DataFrame(
            {
                "trace_id": key["trace_id"].astype(str),
                "gold": [audit_gold[tid] for tid in key["trace_id"].astype(str)],
            }
        )
        rng = np.random.default_rng(SEED_BASE + 100_000 + rep)
        recheck_labels = _recheck_labels(audit_labels, key["stratum"], true_gold, rng)

        plain = run_oneshot(
            corpus,
            audit_labels,
            budget=BUDGET,
            delta=DELTA,
            rule="threshold",
            method="certified",
        )
        rechecked = run_oneshot(
            corpus,
            audit_labels,
            budget=BUDGET,
            delta=DELTA,
            rule="threshold",
            method="certified",
            recheck_labels=recheck_labels,
            recheck_share=RECHECK_SHARE,
        )
        for label, result in (("plain", plain), ("recheck", rechecked)):
            cert = result.certificate
            if not cert["certified"]:
                continue
            outcomes[label]["certified"] += 1
            bound = float(cert["decision"]["risk_upper_bound"])
            true_rate = _retained_true_rate(
                cert, weights_by_key, true_wrong_by_key
            )
            outcomes[label]["bounds"].append(bound)
            outcomes[label]["fraction_retained"].append(
                float(cert["decision"]["fraction_retained"])
            )
            if true_rate > bound + 1e-12:
                outcomes[label]["violations"] += 1

    summary = {}
    for label, outcome in outcomes.items():
        n_cert = outcome["certified"]
        summary[label] = {
            "n_replicates": int(reps),
            "n_certified": int(n_cert),
            "certified_rate": n_cert / reps if reps else 0.0,
            "n_violations": int(outcome["violations"]),
            "violation_rate_over_replicates": outcome["violations"] / reps if reps else 0.0,
            "violation_rate_among_certified": (
                outcome["violations"] / n_cert if n_cert else None
            ),
            "mean_risk_bound": (
                float(np.mean(outcome["bounds"])) if outcome["bounds"] else None
            ),
            "mean_fraction_retained": (
                float(np.mean(outcome["fraction_retained"]))
                if outcome["fraction_retained"]
                else None
            ),
        }
    return {
        "setting": name,
        "audit_labels": AUDIT_LABELS,
        "recheck_labels": RECHECK_LABELS,
        "recheck_share": RECHECK_SHARE,
        "budget": BUDGET,
        "delta": DELTA,
        **summary,
    }


def _fmt_rate(value):
    return "n/a" if value is None else f"{100 * value:.2f}%"


def results_markdown(payload: dict) -> str:
    lines = ["# Recheck validation", ""]
    lines.append(
        "This is a Monte Carlo check, not a proof. The fixed population has three "
        f"accepted strata with known true gold labels. Each replicate draws a "
        f"{payload['audit_labels']}-label stratified audit; the recheck run also draws "
        f"{payload['recheck_labels']} audited labels as a fresh within-stratum SRSWOR "
        f"recheck and spends {100 * payload['recheck_share']:.0f}% of delta on "
        "label-error bounds. In the `label_errors` setting the audit mislabels 10%, 4%, "
        "and 7% of the traces in the three strata; in the `gold_labels` setting every "
        "audit label is true gold. A violation is a certified result whose reported "
        "upper bound is below the true wrong rate of the pool it retained."
    )
    lines.append("")
    lines.append(
        f"Budget: {100 * payload['budget']:.1f}%; delta: {payload['delta']}; "
        f"replicates per setting: {payload['reps']}."
    )
    lines.append("")
    for scenario in payload["scenarios"]:
        lines.append(f"## Setting: `{scenario['setting']}`")
        lines.append("")
        rows = []
        for label, title in (("plain", "Plain audit (assumes gold labels)"), ("recheck", "Audit + recheck")):
            item = scenario[label]
            rows.append(
                [
                    title,
                    f"{item['n_certified']:,} / {item['n_replicates']:,} "
                    f"({100 * item['certified_rate']:.1f}%)",
                    f"{item['n_violations']:,} ({_fmt_rate(item['violation_rate_over_replicates'])})",
                    _fmt_rate(item["violation_rate_among_certified"]),
                    _fmt_rate(item["mean_risk_bound"]),
                ]
            )
        lines.append(
            "| Method | Certified | Violations (per replicate) | Violations among certified | Mean bound |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append("## What this shows and does not show")
    lines.append("")
    lines.append(
        "- Violations are counted over all replicates; the nominal guarantee makes "
        "the probability of a certified result whose bound misses the truth at most delta."
    )
    lines.append(
        "- With noisy audit labels the plain audit can be optimistic and violate its "
        "claimed bound; spending part of delta on recheck bounds restores coverage while "
        "widening bounds and lowering the certification rate."
    )
    lines.append(
        "- When labels are already gold, the recheck still costs some bound width and "
        "certification power because delta is split; it is insurance against label error, "
        "not a free improvement."
    )
    lines.append(
        "- The simulation assumes the recheck labels are correct and the recheck sample is "
        "drawn independently of the audit labels; a biased recheck voids the guarantee."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "results"),
    )
    args = parser.parse_args(argv)
    if args.reps <= 0:
        raise SystemExit("--reps must be positive")
    started = time.time()
    scenarios = [
        run_scenario("label_errors", args.reps),
        run_scenario("gold_labels", args.reps),
    ]
    payload = {
        "schema": "assay.validation.recheck/v1",
        "reps": int(args.reps),
        "budget": BUDGET,
        "delta": DELTA,
        "recheck_share": RECHECK_SHARE,
        "audit_labels": AUDIT_LABELS,
        "recheck_labels": RECHECK_LABELS,
        "seed_base": SEED_BASE,
        "scenarios": scenarios,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "recheck_results.json"
    md_path = out_dir / "RECHECK_RESULTS.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(results_markdown(payload), encoding="utf-8")
    print(results_markdown(payload))
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
