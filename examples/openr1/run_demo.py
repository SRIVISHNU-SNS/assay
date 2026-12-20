"""End-to-end Assay walkthrough on a slice of OpenR1-Math-220k (shard 0).

What this demo is
-----------------
OpenR1-Math-220k is a large rejected-sampling dataset: each prompt has a few
generations (K) and a verifier verdict from Math-Verify (or a Llama judge).
The demo keeps prompts with K = 2 where every accepted trace has a numeric
\\boxed{} final answer and the dataset's reference answer is also numeric.
On those traces the proxy rater in `proxy_labels.py` produces a label by
comparing the two numbers. Those proxy labels stand in for a human gold
audit so the whole workflow can run unattended.

What this demo is not
---------------------
The proxy labels are not human gold labels. The reference answers are not
guaranteed correct, and the comparison only covers a numeric, decidable
slice of the shard. The certificate's guarantee is conditional on the labels
being correct gold labels; here the certificates certify the reference
comparison error rate of this slice. They show that the machinery works and
what its output looks like, not that OpenR1's labels are clean or dirty.

Run:
    python examples/openr1/run_demo.py
    python examples/openr1/run_demo.py --shard path/to/train-00000-of-00010.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from proxy_labels import proxy_label  # noqa: E402

from assay.adapters import convert_openr1  # noqa: E402
from assay.audit import (  # noqa: E402
    design_audit,
    ingest_labels,
    labels_digest,
    load_labels,
    write_design,
    write_labels,
)
from assay.certificate import (  # noqa: E402
    run_oneshot,
    run_twostage,
    verify_certificate,
    write_certificate,
)
from assay.corpus import build_corpus, load_corpus, stratum_label  # noqa: E402
from assay.format import pct  # noqa: E402
from assay.plan import pilot_assumed_risks, plan_audit, plan_markdown  # noqa: E402
from assay.report import build_report  # noqa: E402

SHARD_URL = (
    "https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/resolve/main/"
    "data/train-00000-of-00010.parquet"
)
BUDGET = 0.05
DELTA = 0.10
ONESHOT_LABELS = 400
PILOT_LABELS = 150
CERT_LABELS = 600


def ensure_shard(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SHARD_URL} to {path} (about 204 MB)...")
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(SHARD_URL, timeout=300) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(path)
    return path


def build_demo_corpus(traces_path: Path) -> tuple:
    """Keep K=2 prompts whose accepted traces are all decidable by the proxy rater."""
    traces = pd.read_parquet(traces_path)
    traces["proxy"] = [
        proxy_label(ref, resp) for ref, resp in zip(traces["reference"], traces["response"])
    ]
    keep_prompts = []
    for prompt_id, part in traces.groupby("prompt_id", sort=False):
        accepted = part[part["verdict"]]
        if len(part) == 2 and len(accepted) >= 1 and accepted["proxy"].notna().all():
            keep_prompts.append(prompt_id)
    kept = traces[traces["prompt_id"].isin(set(keep_prompts))].drop(columns="proxy")
    corpus = build_corpus(kept)
    return corpus, traces


def fill_sheet_proxy(design_dir: Path, out_path: Path) -> pd.DataFrame:
    """Act as the rater: read only the blind sheet and the response files."""
    sheet = pd.read_csv(design_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    labels = []
    for row in sheet.itertuples(index=False):
        text = (design_dir / row.response_file).read_text(encoding="utf-8")
        label = proxy_label(row.reference, text)
        if label is None:
            raise RuntimeError(f"proxy rater could not decide blind item {row.trace_id}")
        labels.append(label)
    sheet["rater_label"] = labels
    sheet["confidence"] = "high"
    sheet["notes"] = "proxy label: last boxed numeric value vs dataset reference"
    sheet.to_csv(out_path, index=False)
    return sheet


def roundtrip_verify(out_dir: Path, corpus, pilot_labels: pd.DataFrame | None = None) -> dict:
    cert = json.loads((out_dir / "certificate.json").read_text(encoding="utf-8"))
    labels = load_labels(out_dir / "labels.csv")
    keep = pd.read_csv(out_dir / "keep.csv", dtype={"trace_id": str})
    result = verify_certificate(cert, corpus, labels, pilot_labels=pilot_labels, keep=keep)
    if not result.ok:
        raise RuntimeError("certificate failed verification: " + "; ".join(result.problems))
    return cert


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=str(ROOT / ".cache" / "openr1"))
    parser.add_argument("--shard", default=None, help="path to train-00000-of-00010.parquet")
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()

    cache = Path(args.cache)
    shard = Path(args.shard) if args.shard else cache / "train-00000-of-00010.parquet"
    ensure_shard(shard)
    traces_path = cache / "shard0_traces.parquet"
    if not traces_path.exists():
        convert_openr1(shard, traces_path)

    corpus, all_traces = build_demo_corpus(traces_path)
    corpus_path = cache / "demo_corpus.parquet"
    corpus.traces.to_parquet(corpus_path, index=False)
    corpus = load_corpus(corpus_path)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"Demo corpus: {corpus.n_prompts:,} prompts, {corpus.n_traces:,} traces, "
        f"{corpus.n_accepted:,} accepted, strata "
        + ", ".join(
            f"{stratum_label(k)}={int(w)}"
            for k, w in zip(corpus.keys, corpus.weights)
        )
    )
    report = build_report(corpus, budget=BUDGET, delta=DELTA)
    (out_root / "corpus_report.md").write_text(report, encoding="utf-8")

    summary: dict = {
        "note": "Proxy labels from numeric boxed-answer vs reference comparison; not human gold.",
        "budget": BUDGET,
        "delta": DELTA,
        "corpus": {
            "digest": corpus.digest,
            "n_prompts": corpus.n_prompts,
            "n_traces": corpus.n_traces,
            "n_accepted": corpus.n_accepted,
            "strata": [
                {"stratum": stratum_label(k), "weight": int(w)}
                for k, w in zip(corpus.keys, corpus.weights)
            ],
        },
    }

    # ---- One-shot: 400 labels, proportional allocation, one certification audit ----
    designs = cache / "designs"
    oneshot_design_dir = designs / "oneshot"
    oneshot = design_audit(
        corpus, ONESHOT_LABELS, allocation="proportional", seed=2026, stage="oneshot"
    )
    write_design(oneshot, oneshot_design_dir)
    filled = fill_sheet_proxy(oneshot_design_dir, oneshot_design_dir / "filled_rater_a.csv")
    ing = ingest_labels(oneshot.key, filled, uncertain_as="wrong")
    assert ing.report["n_excluded"] == 0
    oneshot_out = out_root / "oneshot"
    write_labels(ing.labels, oneshot_out / "labels.csv")
    result = run_oneshot(
        corpus,
        ing.labels,
        budget=BUDGET,
        delta=DELTA,
        rule="threshold",
        simultaneous="bonferroni",
        method="certified",
    )
    write_certificate(result.certificate, oneshot_out, result.keep)
    cert = roundtrip_verify(oneshot_out, corpus)
    dec = cert["decision"]
    print(
        f"[one-shot] {cert['audit']['n_labels']} labels, proxy wrong {ing.report['gold_wrong']}; "
        f"certified={cert['certified']}, retained {dec['n_retained']:,} traces "
        f"({pct(dec['fraction_retained'])}), kept strata {dec['retained_names']}, "
        f"bound {pct(dec['risk_upper_bound'], 2)}"
    )
    summary["oneshot"] = {
        "labels": cert["audit"]["n_labels"],
        "labels_wrong_proxy": ing.report["gold_wrong"],
        "certified": cert["certified"],
        "retained": dec["n_retained"],
        "retained_strata": dec["retained_names"],
        "risk_upper_bound": dec["risk_upper_bound"],
        "estimated_risk": dec["estimated_risk"],
        "verified": True,
    }

    # ---- Two-stage: pilot picks the rule, fresh disjoint audit certifies it ----
    two_out = out_root / "twostage"
    pilot_dir = designs / "pilot"
    pilot_design = design_audit(
        corpus, PILOT_LABELS, allocation="equal", seed=2027, stage="pilot"
    )
    write_design(pilot_design, pilot_dir)
    pilot_filled = fill_sheet_proxy(pilot_dir, pilot_dir / "filled_rater_a.csv")
    pilot_ing = ingest_labels(pilot_design.key, pilot_filled, uncertain_as="wrong")
    assert pilot_ing.report["n_excluded"] == 0
    pilot_labels = pilot_ing.labels
    write_labels(pilot_labels, two_out / "pilot_labels.csv")

    pilot_run = run_oneshot(
        corpus, pilot_labels, budget=BUDGET, delta=DELTA, rule="threshold", method="plugin"
    )
    target_keys = [pilot_run.counts.keys[i] for i in range(pilot_run.counts.m) if pilot_run.choice["mask"][i]]
    pilot_rule = pilot_run.choice["rule"]

    cert_dir = designs / "certification"
    cert_design = design_audit(
        corpus,
        CERT_LABELS,
        allocation="equal",
        seed=2028,
        target_keys=target_keys,
        exclude_trace_ids=set(pilot_labels["trace_id"]),
        stage="certification",
        extra_meta={
            "pilot_labels_digest": labels_digest(pilot_labels),
            "pilot_rule": pilot_rule,
            "pilot_retained": [stratum_label(k) for k in target_keys],
        },
    )
    write_design(cert_design, cert_dir)
    cert_filled = fill_sheet_proxy(cert_dir, cert_dir / "filled_rater_a.csv")
    cert_ing = ingest_labels(cert_design.key, cert_filled, uncertain_as="wrong")
    assert cert_ing.report["n_excluded"] == 0
    cert_labels = cert_ing.labels
    write_labels(cert_labels, two_out / "labels.csv")

    two = run_twostage(
        corpus, pilot_labels, cert_labels, budget=BUDGET, delta=DELTA, rule="threshold"
    )
    write_certificate(two.certificate, two_out, two.keep)
    cert2 = roundtrip_verify(two_out, corpus, pilot_labels=pilot_labels)
    dec2 = cert2["decision"]
    rule_text = (
        "none" if pilot_rule is None
        else (f"S>={pilot_rule['min_s']}" if pilot_rule["type"] == "threshold" else "ranked prefix")
    )
    print(
        f"[two-stage] pilot {pilot_ing.report['n_key']} labels picks {rule_text} on "
        f"{[stratum_label(k) for k in target_keys]}; cert {cert_ing.report['n_key']} labels; "
        f"certified={cert2['certified']}, retained {dec2['n_retained']:,} traces, "
        f"bound {pct(dec2['risk_upper_bound'], 2)}"
    )
    summary["twostage"] = {
        "pilot_labels": pilot_ing.report["n_key"],
        "pilot_wrong_proxy": pilot_ing.report["gold_wrong"],
        "pilot_rule": pilot_rule,
        "pilot_kept_strata": [stratum_label(k) for k in target_keys],
        "cert_labels": cert_ing.report["n_key"],
        "cert_wrong_proxy": cert_ing.report["gold_wrong"],
        "certified": cert2["certified"],
        "retained": dec2["n_retained"],
        "retained_strata": dec2["retained_names"],
        "risk_upper_bound": dec2["risk_upper_bound"],
        "estimated_risk": dec2["estimated_risk"],
        "verified": True,
    }

    # ---- Planner from the pilot labels ----
    plan = plan_audit(
        corpus,
        pilot_assumed_risks(corpus, pilot_labels),
        budget=BUDGET,
        delta=DELTA,
        sizes=[200, 400, 800, 1200],
        method="certified",
        allocation="proportional",
        rule="threshold",
        replicates=2000,
        target_fraction=0.90,
        seed=0,
    )
    (out_root / "plan.md").write_text(plan_markdown(plan), encoding="utf-8")
    summary["plan"] = plan["rows"]

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote results to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
