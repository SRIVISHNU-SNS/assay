<p align="center">
  <img src="assets/brand/readme-banner.jpg" alt="Assay" width="820">
</p>

<p align="center">
  <strong>Risk certificates for machine-verified training data.</strong>
</p>

<p align="center">
  <a href="https://srivishnu-sns.github.io/assay/"><strong>Website</strong></a> ·
  <a href="#install">Install</a> ·
  <a href="docs/audit-guide.md">Audit guide</a> ·
  <a href="docs/methods.md">Methods</a> ·
  <a href="docs/certificate-format.md">Certificate format</a> ·
  <a href="examples/openr1/README.md">OpenR1 demo</a>
</p>

<p align="center">
  <a href="https://github.com/SRIVISHNU-SNS/assay/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/SRIVISHNU-SNS/assay/ci.yml?branch=main&style=flat-square&labelColor=1C0911&color=6B1136" alt="CI status"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-6B1136?style=flat-square&labelColor=1C0911" alt="License: Apache 2.0">
  <img src="https://img.shields.io/badge/python-3.10%2B-6B1136?style=flat-square&labelColor=1C0911" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/status-alpha-6B1136?style=flat-square&labelColor=1C0911" alt="Status: alpha">
</p>

Rejection sampling is how a lot of reasoning training data gets made: generate several answers per prompt, keep the ones an automatic verifier accepts. The verifier is wrong on some of what it accepts, and its verdicts alone do not tell you how often. Assay is a Python library and command line tool for measuring that error with a small human audit and, under stated assumptions, certifying it.

From one audit you get a retained subset of the accepted traces, an upper bound on the share of wrong traces in it that holds with probability at least `1 - delta` over the audit sample, and a `certificate.json` that anyone can recompute from the corpus and the labels.

Assay is 0.1.0 (alpha). The API and the certificate schema may change before 1.0.

## What it does

- **Zero-setup Studio.** `assay studio` opens a local browser workbench on `127.0.0.1`: drop in a trace table, read the corpus report, draw a blinded design, download a ready-to-send rater packet, ingest returned sheets, certify, download a certificate and proof pack, and verify a proof pack. There is no account, database, build step, or upload to a service; files stay in the local work folder.
- **Blinded, stratified audit design.** Accepted traces are grouped into strata by `(K, S)`: how many traces the prompt had and how many the verifier accepted, optionally crossed with a group column. `assay design` draws a simple random sample without replacement in each stratum, gives every sampled trace a random blind id, and writes a rater sheet, response files, and a separate private key. Raters never see `K`, `S`, the verifier verdict, or the real trace id.
- **Offline rater app.** Every design also writes `rater.html`, a single self-contained page the rater can open by double-clicking. It shows one blinded item at a time with keyboard shortcuts, saves progress in the browser, and exports a `sheet.csv` that `assay ingest` accepts unchanged. The page carries only blind ids, prompts, references, and responses: no key, stratum, real trace id, or look assignment.
- **Automatic column detection.** Common table layouts load without hand-written column flags: `detect_columns` and CLI `--auto-columns` recognize aliases such as `question_id`, `correct`, `source`, `question`, `answer`, and `generation` when the canonical column name is absent. Studio always uses this detection. The default loader still uses the canonical names exactly.
- **Label ingestion.** One or two raters, optional adjudication, a stated policy for `UNCERTAIN`, raw agreement and Cohen's kappa, and resolution of blind ids back to real trace ids.
- **Seeded rater checks.** Plant items with known gold labels into the blinded sheet (`assay design --seed-items`), shuffled with the audit sample under the same blind ids. `assay ingest` reports each rater's accuracy with a 95% interval, miss rate and false-alarm rate with upper limits, and advisory warnings when the check is too small or accuracy is weak. Seeds never enter the resolved labels or a certificate.
- **Judge screening with an exact guarantee.** A cheap automatic judge (a model call, heuristic, or string check) can label every accepted trace clean, wrong, or uncertain before the human audit (`--judge-labels`). Raters sample only the judge-clean traces, and the same exact bound covers the retained judge-clean pool without assuming anything about the judge's accuracy. A useful judge lets the same label budget keep far more of the corpus; an uninformative or adversarial judge reduces what is kept or leaves a dirtier pool for the audit to catch. Flagged traces are dropped and stay outside the certificate.
- **Label-error recheck for one-shot and sequential certificates.** A small independent recheck sample of the audited traces can bound how many audit labels were wrong. `assay recheck` draws a fresh blinded SRSWOR sample within each stratum from the audited traces; `assay certify --recheck-labels ...` widens the per-stratum wrong counts by an exact hypergeometric upper bound on mislabeled audit labels and splits `delta` between audit-sampling and label-error bounds. For sequential audits, each recheck label maps back to its original audit label's look and the bounds use cumulative recheck counts at each look, with `delta / K` split per look between the audit and recheck sides. Under the assumptions that the recheck labels are gold and the recheck sample is independent, the same `1 - delta` guarantee holds even if rater or auditor labels contain errors. The cost is wider bounds and some loss of certification power when labels are already clean.
- **Exact finite-population bounds.** `hypergeom_upper` inverts the hypergeometric law of a sample drawn without replacement, so there is no large-stratum or normal approximation. Simultaneous coverage across strata uses Bonferroni or Sidak. A binomial Clopper-Pearson limit is not used, because it is not always conservative under sampling without replacement; `docs/methods.md` has the counterexample.
- **Certified procedures.**
  - *One-shot* (`assay certify --method certified`): one audit, a simultaneous exact bound for every stratum, and the largest threshold or ranked candidate set whose weighted bound fits the budget.
  - *Two-stage* (`--method twostage`): a cheap pilot audit picks the retained strata by point estimate, then a fresh disjoint certification audit bounds the unseen remainder of those strata. The bound is conditional on the pilot and uses a union bound over the strata the pilot kept.
  - *Sequential* (`--method sequential`, method `sequential_cp`): pre-register `K` looks with `assay design --looks K`. Within each stratum the sampled labels are split into nested batches and carried in the private key's `look` column. Each look spends `delta / K` and uses simultaneous exact bounds over strata; a union bound over looks and strata gives the same `1 - delta` guarantee. The procedure stops at the first look whose chosen set fits the budget and reports that stopping look in the certificate. Recheck labels are supported here as well: cumulative recheck evidence at look `k` adjusts cumulative audit counts at look `k`, with each look's `delta / K` split between the audit and recheck sides.
  - A `plugin` method is available for exploratory looks. It uses point estimates, claims no guarantee, and says so in every output.
- **Certificates that can be checked.** `certificate.json`, `certificate.md`, `keep.csv`, and `labels.csv` (demo). `assay verify` and `verify_certificate` recompute the whole certificate from the corpus, the labels, the optional pilot labels, the optional judge labels, the optional recheck labels, and the keep list, and report every mismatch.
- **Portable proof packs.** `assay certify` also writes `proof.assay`, a single-file proof pack (schema `assay.proof/v1`) containing the certificate, its markdown summary, a minimal canonical corpus, the labels, optional pilot, judge, or recheck labels, the keep list, and a manifest with the size and SHA-256 of every member. `assay verify proof.assay` checks the manifest and recomputes the certificate offline with no separate corpus or labels files.
- **Audit size planning.** `assay plan` simulates one-shot and two-stage audits under assumed stratum risks to estimate the label budget needed for a target chance of certifying and keeping enough of the pool.
- **Corpus reporting.** Strata, trace-weighted versus prompt-balanced views, a model-based sensitivity table that needs no labels, and audit tables once labels exist.
- **OpenR1-Math-220k adapter** (`assay convert --format openr1`) and an end to end demo on a slice of shard 0.

## Install

Until the package is on PyPI, install from GitHub:

```
pip install git+https://github.com/SRIVISHNU-SNS/assay.git
```

The distribution is named `assay-curation` (the name `assay` is taken on PyPI). The import name is `assay` and the command is `assay`.

For development:

```
git clone https://github.com/SRIVISHNU-SNS/assay.git
cd assay
pip install -e ".[dev]"
pytest
```

Assay needs Python 3.10 or newer and pulls in numpy, scipy, pandas, and pyarrow.

## Zero-setup Studio

The fastest path from a trace table to a certificate is the local workbench:

```
assay studio
```

This starts Assay Studio on `http://127.0.0.1:8765/` and opens the page in your browser. It is one page with five steps: upload a corpus (columns are detected automatically and shown), view the corpus report, draw a blinded design with optional judge labels, seed items, or pre-registered sequential looks, upload the returned rater sheets to ingest, certify, and verify a proof pack. The design step produces a ready-to-send `rater_packet.zip` containing `sheet.csv`, `rater.html`, `RATER_INSTRUCTIONS.md`, and `responses/`, plus the private `key.csv` for the organizer.

Everything runs locally on `127.0.0.1` with no account, database, or network call. Files are written under `assay-studio/` by default; use `--workdir`, `--port 0`, `--host`, or `--no-browser` as needed. Studio calls the same Python functions as the CLI and writes ordinary Assay files, so any result can be reproduced later with `assay verify proof.assay`.

## Quick start with the CLI

A trace table has one row per generation with `trace_id`, `prompt_id`, and `verdict` (the verifier's decision); `K` and `S` are derived from those rows. When `trace_id` is missing, `load_traces` and the CLI generate ids as `<prompt_id>#<position>`. `problem`, `reference`, and `response` are optional text columns. If the table uses common aliases such as `question_id`, `correct`, `source`, `question`, `answer`, or `generation`, add `--auto-columns` to any command that reads a corpus; the default still uses the canonical names. See `docs/audit-guide.md` for the table format and the full workflow.

```
# 1. Look at the corpus before spending on labels.
assay report corpus.parquet --budget 0.05 --delta 0.10

# 2. Draw a blinded audit of 400 accepted traces.
assay design corpus.parquet --n 400 --allocation proportional --seed 2026 --out audit/main
#    Send audit/main/sheet.csv (or the offline rater.html), audit/main/responses/,
#    and audit/main/RATER_INSTRUCTIONS.md to the rater. Keep audit/main/key.csv private.

# 3. Resolve the returned sheet.
assay ingest --key audit/main/key.csv --rater-a audit/main/rater_a.csv \
    --uncertain-as wrong --out audit/main/labels.csv

# 4. Certify what can be kept under a 5% budget at 90% confidence.
assay certify corpus.parquet --labels audit/main/labels.csv \
    --method certified --rule threshold --budget 0.05 --delta 0.10 \
    --out results/oneshot

# 5. Recompute the certificate from the corpus and labels, or verify the proof pack offline.
assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv --keep results/oneshot/keep.csv
assay verify results/oneshot/proof.assay
```

`assay certify` writes `certificate.json`, `certificate.md`, `proof.assay`, and, when something is retained, `keep.csv` (one row per accepted trace, `keep` is 0 or 1). If no candidate meets the budget, the result is not certified, nothing is retained, and `keep.csv` is not written. `proof.assay` is a self-contained proof pack with the certificate, minimal canonical corpus, labels, optional pilot or judge labels, keep list, and a SHA-256 manifest; `assay verify proof.assay` checks it and recomputes the certificate without any other files. Someone who wants to verify from their own copy of the data can still use the `certificate.json` form with the corpus and labels.

For a two-stage audit, label a pilot, draw the certification sample from the traces the pilot kept (excluding every pilot trace), and certify:

```
assay design corpus.parquet --n 600 --allocation equal --seed 2028 --for-cert \
    --pilot-labels pilot_labels.csv --budget 0.05 --rule threshold --out audit/certification
#    ... label and ingest audit/certification ...
assay certify corpus.parquet --method twostage --pilot-labels pilot_labels.csv \
    --labels audit/certification/labels.csv --rule threshold --budget 0.05 --delta 0.10 \
    --out results/twostage
```

For a sequential audit, pre-register the looks at design time:

```
assay design corpus.parquet --n 600 --looks 3 --allocation proportional \
    --seed 2029 --out audit/sequential
#    ... label and ingest; labels carry the look assignment from the private key ...
assay certify corpus.parquet --labels audit/sequential/labels.csv \
    --method sequential --looks 3 --budget 0.05 --delta 0.10 --out results/sequential
```

The sequential procedure spends `delta / 3` per look, uses simultaneous exact bounds over strata within each look, and stops at the first look whose chosen set meets the budget. The certificate records the stopping look and the history of looks; labels in later looks are not used once it stops.

To protect a one-shot or sequential certificate against wrong audit labels, draw a fresh recheck sample of the audited traces, relabel it with the same blinded tools, and pass the resolved recheck labels at certify and verify time:

```
assay recheck --design audit/main --labels audit/main/labels.csv \
    --n 100 --allocation proportional --seed 2030 --out audit/recheck
#    ... label audit/recheck with a rater and ingest it to audit/recheck/labels.csv ...
assay certify corpus.parquet --labels audit/main/labels.csv \
    --recheck-labels audit/recheck/labels.csv --recheck-share 0.5 \
    --method certified --rule threshold --budget 0.05 --delta 0.10 \
    --out results/oneshot
assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv --recheck-labels audit/recheck/labels.csv \
    --keep results/oneshot/keep.csv
```

The recheck spends `recheck_share` of `delta` on an exact upper bound on mislabeled audit labels in each stratum, adjusts each stratum's wrong count upward by that bound, and spends the rest of `delta` on the audit-sampling bound, combined by a union bound. Strata with no recheck labels get upper bound `1.0` and a warning. Recheck is supported for the one-shot and sequential certified methods and works with judge screening as well. For a sequential audit, pass the same recheck labels with `--method sequential --looks K`; each recheck trace maps to its original audit label's `look`, and look `k` uses cumulative recheck counts from labels with `look <= k`. The top-level `recheck` counts cover the whole recheck file, while `recheck.strata`, the `strata` rows, and the `sequential.history` rows report cumulative counts through the final reported look; recheck labels matching later looks are unused after an early stop and produce a warning. `docs/audit-guide.md` covers the workflow and what voids the guarantee.

The CLI reference is `assay <command> --help` for `report`, `design`, `recheck`, `ingest`, `certify`, `verify`, `plan`, `studio`, and `convert`.

If an automatic judge has labeled every accepted trace, add `--judge-labels judge.csv` to `report`, `plan`, `design`, `certify`, and `verify`. The file has `trace_id` and `judge_label` (or `label`) columns: `1` means clean and is a candidate for retention, `0` or `UNCERTAIN` flags the trace and drops it.

```
assay design corpus.parquet --n 400 --allocation proportional --seed 2026 \
    --judge-labels judge.csv --out audit/main
#    ... label and ingest audit/main as above ...

assay certify corpus.parquet --labels audit/main/labels.csv \
    --judge-labels judge.csv --budget 0.05 --delta 0.10 --out results/oneshot

assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv --judge-labels judge.csv \
    --keep results/oneshot/keep.csv
```

Only judge-clean accepted traces are sampled or kept. `certificate.json` gains a `screening` block with the judge labels digest and clean and flagged counts, and `keep.csv` still lists every accepted trace, with flagged ones marked `keep = 0`. Freeze the judge labels before drawing the sample and keep the file: `verify` refuses a screened certificate without the same judge labels, and the certificate's guarantee does not depend on the judge being right. `docs/audit-guide.md` covers the table format and the failure modes.

## Quick start with Python

```python
import numpy as np
import pandas as pd

from assay import build_corpus, design_audit, ingest_labels, run_oneshot, verify_certificate
from assay.audit import write_design
from assay.certificate import write_certificate

# One row per generation. verdict is the verifier's decision.
rows = []
for p in range(40):
    verdicts = [True, bool(p % 2)] if p < 20 else [True, True]
    for j, ok in enumerate(verdicts):
        rows.append(
            {"trace_id": f"p{p}#{j}", "prompt_id": f"p{p}", "verdict": ok, "response": f"answer {p}.{j}"}
        )
corpus = build_corpus(pd.DataFrame(rows))
# 70 accepted traces in two strata: K=2,S=1 (10 traces) and K=2,S=2 (60 traces).

# Stratified SRSWOR with random blind ids. Write the rater packet.
design = design_audit(corpus, n=20, allocation="equal", seed=7)
write_design(design, "audit")          # sheet.csv, key.csv, rater.html, responses/, RATER_INSTRUCTIONS.md

# Stand-in for a returned rater sheet: every audited trace was marked correct.
# (In a real audit the rater fills sheet.csv and never sees key.csv.)
filled = design.sheet.copy()
filled["rater_label"] = 1
labels = ingest_labels(design.key, filled, uncertain_as="wrong").labels

# Exact bounds and the largest candidate under the budget.
result = run_oneshot(corpus, labels, budget=0.30, delta=0.10, rule="threshold")
write_certificate(result.certificate, "cert", result.keep)

cert = result.certificate
print(cert["certified"], cert["decision"]["retained_names"], cert["decision"]["risk_upper_bound"])
# True ['K=2,S=1', 'K=2,S=2'] 0.2

check = verify_certificate(cert, corpus, labels, keep=result.keep)
assert check.ok
```

In this toy example the audit is a census of the small `K=2,S=1` stratum (10 labels for 10 traces), so its bound is exactly the observed rate, while the large stratum is sampled 10 of 60 and its bound stays above zero even though every audited trace was marked correct. The full API is exported from `assay`; `assay.plan` and `assay.report` hold the planner and report functions. For tables with aliased columns, `load_corpus(path, auto_columns=True)` or `detect_columns(df.columns)` gives the same detection as `--auto-columns`. For sequential audits, pass `looks=K` to `design_audit`, let `ingest_labels` carry the `look` column into the labels, call `run_sequential(corpus, labels, looks=K, ...)` (optionally with `recheck_labels=...` and `recheck_share=0.5`), and write a portable pack with `write_proof_pack(path, cert, corpus, labels, keep=keep, recheck_labels=...)`.

The same workflow with a judge screen uses `screen_corpus`, which validates the judge labels once and returns a reusable `JudgeScreen` with per-stratum clean counts and a digest:

```python
from assay import screen_corpus

# Pretend the judge flags every trace ending in "#1"; in a real run these labels come from your judge.
judge = pd.DataFrame(
    {
        "trace_id": corpus.accepted["trace_id"].astype(str),
        "judge_label": [0 if t.endswith("#1") else 1 for t in corpus.accepted["trace_id"]],
    }
)
screen = screen_corpus(corpus, judge)
design = design_audit(corpus, n=20, allocation="equal", seed=7, judge_labels=screen)
# ... label the sheet and ingest it to get labels ...
result = run_oneshot(corpus, labels, budget=0.30, delta=0.10, judge_labels=screen)
assert verify_certificate(result.certificate, corpus, labels, keep=result.keep, judge_labels=screen).ok
```

`design_audit`, `run_oneshot`, `run_twostage`, `verify_certificate`, `build_report`, and `plan_audit` accept `judge_labels=` as a table or as the `JudgeScreen`; reusing the screen avoids re-validating the table. Here the judge flags 30 of the 60 traces in `K=2,S=2` and leaves `K=2,S=1` untouched, so the audit samples only the 40 judge-clean traces; with every audited trace marked correct, all 40 are retained (57.1% of the 70 accepted traces) and the 30 flagged traces are dropped.

## What a certificate looks like

From the one-shot demo in `examples/openr1/results/oneshot/certificate.md`:

> - Corpus: 3,781 prompts, 7,562 traces, 6,972 accepted by the verifier
> - Corpus digest: `sha256:eef64aea6fa93319bf68d53b49f940463c26c486215f8fa52d46dfd849a50b94`
> - Method: `oneshot_cp`
> - Budget: 5.00% wrong traces in the retained pool
> - Confidence: 90% (delta = 0.1)
> - Rule family: threshold
> - Retained: 6,382 accepted traces (91.5%) from 1 strata
> - Estimated wrong rate in the retained pool: 2.59%
> - Upper bound on the wrong rate of the retained pool: 4.20%
>
> ## What this certifies
>
> With probability at least 0.90, at most 4.20% of the retained traces are wrong (the budget was 5.00%). The guarantee covers the pool actually kept from this corpus. It rests on two assumptions: the audit labels are correct gold labels, and they were collected on a probability sample of each stratum (as `assay design` draws) independently of the verifier's verdict.

The JSON record carries the same numbers plus per-stratum counts, bounds, the labels digest, and the keep digest. Sequential certificates use method `sequential_cp` and add a `sequential` block with `n_looks`, `alpha_per_look`, `stopping_look`, and a per-look history; `certificate.md` shows a "Sequential looks" table. A judge-screened certificate adds an optional `screening` block with the judge labels digest and clean and flagged counts; its stratum rows add `n_accepted` and `n_flagged`, and its guarantee names the retained judge-clean pool. A rechecked one-shot or sequential certificate adds a `recheck` block with the recheck labels digest, mismatch count, delta split, and per-stratum label-error bounds; its stratum rows add `n_rechecked`, `n_mismatches`, `max_mislabels`, `n_wrong_adjusted`, `alpha_recheck`, and `upper_bound_before`, and `parameters.recheck_share` records the delta split. On a sequential certificate the top-level recheck counts cover the whole recheck file, while the per-stratum fields and `sequential.history` report cumulative counts and bounds through the stopping look; history rows also carry `n_rechecked`, `n_mismatches`, and `recheck_strata`. `docs/certificate-format.md` describes every field, the proof pack contents, and what `assay verify` checks.

## Example on OpenR1-Math-220k

`examples/openr1/run_demo.py` runs the whole workflow on a slice of shard 0 of [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k): 3,781 prompts with `K = 2`, of which 6,972 traces were accepted, in two strata.

| Audit | Labels | Certified | Retained | Estimated wrong rate | Upper bound (90%) |
|---|---|---:|---:|---:|---:|
| One-shot, proportional | 400 | yes | 6,382 (91.5%) | 2.59% | 4.20% |
| Two-stage, equal | 150 pilot + 600 certification | yes | 6,972 (100%) | 3.00% | 4.63% |

With 400 labels, the one-shot rule keeps only `K=2,S=2` and drops the singleton stratum (8.5% of accepted traces, 8 wrong in 34 labels). The two-stage audit uses the pilot to propose keeping everything, then certifies that choice with a fresh 600-label sample. `examples/openr1/results/plan.md` turns the pilot estimates into a label budget guide: a 27% chance of certification at 200 labels, 79% at 800, and 92% at 1,200.

**The demo labels are not human gold labels.** No human rated these traces. The demo's labels come from an automated comparison of the trace's last boxed numeric answer with the dataset's reference answer, on the subset of `K = 2` prompts where both are plain numbers. The reference answers are not always right, and the comparison is narrow. The certificates above therefore certify the error rate of that reference comparison on that slice under the same sampling assumptions, not OpenR1-Math-220k's true label noise, and they say nothing about the rest of the dataset. The demo shows that the machinery works and what its output looks like. See `examples/openr1/README.md` for details, including the comparison's provenance.

## Validation

`validation/coverage.py` checks the implementation and illustrates how conservative the bounds are. It builds a fixed synthetic population with four strata and known gold labels, repeats the full workflow (blinded design, labels resolved from the gold, `run_oneshot`, `run_twostage`, plus the plugin rule on the same labels) for thousands of replicates, and compares each certificate's upper bound and the budget against the true wrong rate of the pool it retained.

The saved run is 3,000 replicates on a synthetic four-stratum corpus at a 7% budget and 90% confidence (`delta = 0.10`), threshold rule, Bonferroni calibration, with 800 labels for one-shot and 150 pilot plus 600 certification labels for two-stage. Every rate is out of all 3,000 replicates; a replicate that does not certify retains nothing and cannot violate a bound.

| Procedure | Labels per replicate | Certified | Bound violations (95% UCL) | Budget violations (95% UCL) | Mean kept share |
|---|---:|---:|---|---|---:|
| One-shot, certified | 800 | 99.5% | 0 of 3,000 (0.10%) | 0 of 3,000 (0.10%) | 60.8% |
| Two-stage, certified | 750 | 52.8% | 27 of 3,000, 0.90% (1.24%) | 0 of 3,000 (0.10%) | 39.7% |

Both certified procedures stay inside `delta = 10%`: the 95% upper confidence limit on the bound-violation rate is 0.10% for one-shot and 1.24% for two-stage, and no certified run kept a pool whose true wrong rate was above budget. The bounds are visibly conservative, which is the price of an exact finite-population guarantee with discrete counts: when certified, the mean upper bound was 5.55% against a mean true wrong rate of 2.78% for one-shot and 3.45% for two-stage. The two-stage rule also certifies less often (52.8%) because its 150-label pilot has to propose a set before 600 fresh labels test it.

The plugin comparator, run on the same 800-label audits with no guarantee, selected a set every time; the selected pool's true wrong rate was above budget in 664 of 3,000 replicates (22.13%, 95% UCL 23.42%), the point estimate sat below the true wrong rate in 1,217 replicates (40.57%, 95% UCL 42.06%), and the mean kept share was 87.0%. The whole pool's true wrong rate in this population is 7.33% against a 7% budget, so keeping it is a violation.

`validation/judge.py` checks judge screening in the same spirit. It builds a fixed four-stratum population (700 prompts, 1,400 accepted traces, true wrong rate 8.93%), fixes three judges once before any audit is drawn (useful, uninformative, and adversarial) and repeats the one-shot certified audit on each judge's clean pool for 1,000 replicates at a 7% budget and 90% confidence with 400 labels (one run uses 200). The adversarial judge catches only 10% of wrong traces while flagging 60% of correct ones, so its clean pool is dirtier than the accepted corpus (true wrong rate 18.39%). Every rate below is out of all 1,000 replicates; an uncertified replicate retains nothing and cannot violate a bound or the budget.

| Audit (400 labels unless noted) | Judge-clean / flagged | Clean pool's true wrong rate | Certified | Bound violations (95% UCL) | Budget violations (95% UCL) | Mean kept share | Mean true wrong rate when certified |
|---|---:|---:|---:|---|---|---:|---:|
| No judge (accepted pool) | 1,400 / 0 | 8.93% | 86.6% | 0 (0.30%) | 0 (0.30%) | 26.6% | 1.63% |
| Useful judge | 1,190 / 210 | 2.86% | 100% | 0 (0.30%) | 0 (0.30%) | 79.2% | 2.42% |
| Useful judge, 200 labels | 1,190 / 210 | 2.86% | 100% | 0 (0.30%) | 0 (0.30%) | 27.8% | 0.07% |
| Uninformative judge | 840 / 560 | 9.05% | 54.6% | 0 (0.30%) | 0 (0.30%) | 14.0% | 2.85% |
| Adversarial judge | 609 / 791 | 18.39% | 37.0% | 24, 2.40% (3.36%) | 0 (0.30%) | 4.1% | 3.82% |

Across all five certified procedures the largest 95% upper confidence limit on the bound-violation rate is 3.36% and on the budget-violation rate is 0.30%, both below `delta = 10%`. The judge's accuracy never enters the bound: for a fixed judge screen the judge-clean traces in each stratum are a fixed finite pool before sampling, so the hypergeometric argument is exact whatever the judge's error rate. A useful judge lowers the clean pool's wrong rate enough that the same 400 labels keep more of the corpus, and 200 labels still certify every replicate. The uninformative judge shrinks the retained pool without making it cleaner; the adversarial judge leaves a pool dirtier than the accepted corpus, so certification is harder and retentions are smaller. Those are costs of a bad judge, not failures of the guarantee.

`validation/recheck.py` checks the label-error protection. It builds a fixed three-stratum population with known gold labels, draws 500 replicates of a 180-label stratified audit plus, in the recheck arm, a fresh 90-label within-stratum recheck at `share = 0.5`, a 20% budget, and `delta = 0.10`. In the `label_errors` setting the audit mislabels 10%, 4%, and 7% of traces in the three strata, so the plain audit can be fooled; in the `gold_labels` setting every audit label is true gold. A violation is a certified result whose reported upper bound is below the true wrong rate of its retained pool.

| Setting | Method | Certified | Bound violations | Mean bound |
|---|---|---:|---:|---:|
| `label_errors` | Plain audit (assumes gold labels) | 500 / 500 (100.0%) | 101 (20.20%) | 8.70% |
| `label_errors` | Audit + recheck | 45 / 500 (9.0%) | 0 (0.00%) | 18.45% |
| `gold_labels` | Plain audit (assumes gold labels) | 500 / 500 (100.0%) | 1 (0.20%) | 13.37% |
| `gold_labels` | Audit + recheck | 295 / 500 (59.0%) | 0 (0.00%) | 18.77% |

With noisy audit labels the plain audit violates its claimed bound in about a fifth of replicates; the recheck restores coverage at the cost of much wider bounds and far fewer certified runs. When labels are already gold the recheck still lowers certification from 100% to 59% because `delta` is split: it is insurance against label error, not a free improvement. The simulation assumes the recheck sample is independent and the recheck labels are gold.

All three populations are synthetic, only one configuration is simulated in each, and the guarantees come from the proof in `docs/methods.md`; the simulations support the claims and show the cost of exactness. Full output and limitations are in `validation/results/RESULTS.md`, `validation/results/JUDGE_RESULTS.md`, and `validation/results/RECHECK_RESULTS.md`.

## What the guarantee assumes

The bounds are exact given the design, and the documentation is explicit about what voids them (see `docs/methods.md`):

- **The audit labels must be correct unless a recheck bounds label error.** Two raters with adjudication, a reported kappa, and seeded check items reduce the risk and can flag a rater who is getting items wrong; they do not remove the risk. A one-shot or sequential recheck bounds how many audit labels could be wrong, but it assumes the recheck sample is a fresh independent SRSWOR within each audited stratum and the recheck labels are themselves gold.
- **In a screened audit, the judge labels must be fixed before sampling.** Assay does not assume the judge is accurate: the bound covers whatever judge-clean pool the labels define, and a bad judge costs retained data or leaves a dirtier pool for the audit to catch. But changing the judge or its threshold after seeing audit labels and reusing the same audit breaks the guarantee, and the certificate says nothing about the wrong rate of flagged traces. The judge labels digest binds the screen and catches a swapped file.
- **The sample must follow the design.** Stratified simple random sampling without replacement, independent across strata, with sample sizes fixed before labels are seen. Dropping sampled items based on their content breaks the guarantee. `UNCERTAIN` defaults to wrong for that reason.
- **In a sequential audit, the looks must be pre-registered.** Decide `K` and draw the design with `looks=K` before any labels are seen. Do not add looks, change the look assignments, or report a later look when an earlier look already certified; `run_sequential` stops at the first certifying look and records it. The look digest catches a changed assignment.
- **The verifier verdicts define the pool.** Assay audits correctness among accepted traces. It does not measure the verifier's recall or the quality of rejected traces.
- **The estimand is trace-weighted.** Every accepted trace counts once. Prompt-balanced or token-weighted training is a different quantity.
- **The certificate is about one corpus.** It does not transfer to a new shard, a changed verifier, or a refiltered corpus; the corpus digest catches changes.
- **A proof pack does not strengthen the assumptions.** It makes a certificate self-contained and detects edited files through the manifest, but verification still cannot establish that labels are correct or that the sample was drawn as designed.
- **No guarantee without a certified method.** `plugin` output is a point estimate, marked `certified: null`, and must not be reported as a certificate. The certificate also says nothing about model quality after training.

## Documentation

| Document | Contents |
|---|---|
| `docs/methods.md` | Setting, exact hypergeometric bound and proof, binomial counterexample, simultaneous bounds, one-shot, two-stage, and sequential rules and proofs, judge screening and its proof, label-error recheck and its proof, plugin selection, assumptions, seed-based rater checks, planner, validation. |
| `docs/audit-guide.md` | Step by step CLI guide to running an audit, from trace table to verified certificate, with Studio, the offline rater app, rater rules, seeded checks, judge screening, sequential looks, label-error recheck, proof packs, and ingestion rules. |
| `docs/certificate-format.md` | Certificate JSON schema, sequential block, digests, optional judge screening and recheck blocks, method identifiers, proof pack format, and what `assay verify` checks. |
| `examples/openr1/README.md` | The OpenR1-Math-220k demo, its numbers, proxy label caveat, and provenance. |
| `validation/results/RESULTS.md` | Generated validation report for the certified rules, with setup, results, and limitations. |
| `validation/results/JUDGE_RESULTS.md` | Generated validation report for judge screening under imperfect judges. |
| `validation/results/RECHECK_RESULTS.md` | Validation report for label-error protection under noisy and gold audit labels. |
| `assets/brand/README.md` | Brand: the bracket-dot mark, serif wordmark, palette, typography, asset list, and usage rules. |
| `CHANGELOG.md` | Release notes. |

## Brand

The mark is one halftone dot held low between two square brackets: one cell of
the screen, kept between the bounds that make it a certificate. The wordmark
is **assay** in Instrument Serif, outlined. The banner, marks, wordmark,
favicon, avatar, brand sheet, and social preview are in `assets/brand/`, along
with the source halftone image; see `assets/brand/README.md` for the palette,
type, and usage rules. The same fullmark heads the docs, validation report,
OpenR1 example, and contributing guide.

## Development

```
pip install -e ".[dev]"
pytest
ruff check assay tests examples validation
python validation/coverage.py --reps 300   # quick validation run
python validation/judge.py --reps 300      # quick judge-screening validation run
python validation/recheck.py --reps 100    # quick label-error recheck validation run
```

The test suite covers the statistics (including a brute-force coverage check and the binomial counterexample), corpus handling and auto column detection, design and ingestion, the offline rater app, judge screening, one-shot, two-stage, and sequential certification, label-error recheck, proof packs, verification, Studio, planning, reporting, adapters, and the CLI. Contributions are welcome; see `CONTRIBUTING.md`. Security issues: see `SECURITY.md`.

## Citation and license

If you use Assay in research, cite it with the metadata in `CITATION.cff`. Released under the Apache License 2.0; see `LICENSE`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/assay-fullmark-reverse.svg">
    <img src="assets/brand/assay-fullmark.svg" alt="Assay" width="200">
  </picture>
</p>
