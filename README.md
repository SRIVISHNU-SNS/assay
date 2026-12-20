# Assay

Risk certificates for machine-verified training data.

Rejection sampling is how a lot of reasoning training data gets made: generate several answers per prompt, keep the ones an automatic verifier accepts. The verifier is wrong on some of what it accepts, and its verdicts alone do not tell you how often. Assay is a Python library and command line tool for measuring that error with a small human audit and, under stated assumptions, certifying it.

From one audit you get a retained subset of the accepted traces, an upper bound on the share of wrong traces in it that holds with probability at least `1 - delta` over the audit sample, and a `certificate.json` that anyone can recompute from the corpus and the labels.

Assay is 0.1.0 (alpha). The API and the certificate schema may change before 1.0.

## What it does

- **Blinded, stratified audit design.** Accepted traces are grouped into strata by `(K, S)`: how many traces the prompt had and how many the verifier accepted, optionally crossed with a group column. `assay design` draws a simple random sample without replacement in each stratum, gives every sampled trace a random blind id, and writes a rater sheet, response files, and a separate private key. Raters never see `K`, `S`, the verifier verdict, or the real trace id.
- **Label ingestion.** One or two raters, optional adjudication, a stated policy for `UNCERTAIN`, raw agreement and Cohen's kappa, and resolution of blind ids back to real trace ids.
- **Seeded rater checks.** Plant items with known gold labels into the blinded sheet (`assay design --seed-items`), shuffled with the audit sample under the same blind ids. `assay ingest` reports each rater's accuracy with a 95% interval, miss rate and false-alarm rate with upper limits, and advisory warnings when the check is too small or accuracy is weak. Seeds never enter the resolved labels or a certificate.
- **Exact finite-population bounds.** `hypergeom_upper` inverts the hypergeometric law of a sample drawn without replacement, so there is no large-stratum or normal approximation. Simultaneous coverage across strata uses Bonferroni or Sidak. A binomial Clopper-Pearson limit is not used, because it is not always conservative under sampling without replacement; `docs/methods.md` has the counterexample.
- **Two certified procedures.**
  - *One-shot* (`assay certify --method certified`): one audit, a simultaneous exact bound for every stratum, and the largest threshold or ranked candidate set whose weighted bound fits the budget.
  - *Two-stage* (`--method twostage`): a cheap pilot audit picks the retained strata by point estimate, then a fresh disjoint certification audit bounds the unseen remainder of those strata. The bound is conditional on the pilot and uses a union bound over the strata the pilot kept.
  - A `plugin` method is available for exploratory looks. It uses point estimates, claims no guarantee, and says so in every output.
- **Certificates that can be checked.** `certificate.json`, `certificate.md`, `keep.csv`, and `labels.csv` (demo). `assay verify` and `verify_certificate` recompute the whole certificate from the corpus, the labels, the optional pilot labels, and the keep list, and report every mismatch.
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

## Quick start with the CLI

A trace table has one row per generation with `trace_id`, `prompt_id`, and `verdict` (the verifier's decision); `K` and `S` are derived from those rows. When `trace_id` is missing, `load_traces` and the CLI generate ids as `<prompt_id>#<position>`. `problem`, `reference`, and `response` are optional text columns. See `docs/audit-guide.md` for the table format and the full workflow.

```
# 1. Look at the corpus before spending on labels.
assay report corpus.parquet --budget 0.05 --delta 0.10

# 2. Draw a blinded audit of 400 accepted traces.
assay design corpus.parquet --n 400 --allocation proportional --seed 2026 --out audit/main
#    Send audit/main/sheet.csv, audit/main/responses/, and audit/main/RATER_INSTRUCTIONS.md
#    to the rater. Keep audit/main/key.csv private.

# 3. Resolve the returned sheet.
assay ingest --key audit/main/key.csv --rater-a audit/main/rater_a.csv \
    --uncertain-as wrong --out audit/main/labels.csv

# 4. Certify what can be kept under a 5% budget at 90% confidence.
assay certify corpus.parquet --labels audit/main/labels.csv \
    --method certified --rule threshold --budget 0.05 --delta 0.10 \
    --out results/oneshot

# 5. Recompute the certificate from the corpus and labels.
assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv --keep results/oneshot/keep.csv
```

`assay certify` writes `certificate.json`, `certificate.md`, and, when something is retained, `keep.csv` (one row per accepted trace, `keep` is 0 or 1). If no candidate meets the budget, the result is not certified, nothing is retained, and `keep.csv` is not written.

For a two-stage audit, label a pilot, draw the certification sample from the traces the pilot kept (excluding every pilot trace), and certify:

```
assay design corpus.parquet --n 600 --allocation equal --seed 2028 --for-cert \
    --pilot-labels pilot_labels.csv --budget 0.05 --rule threshold --out audit/certification
#    ... label and ingest audit/certification ...
assay certify corpus.parquet --method twostage --pilot-labels pilot_labels.csv \
    --labels audit/certification/labels.csv --rule threshold --budget 0.05 --delta 0.10 \
    --out results/twostage
```

The CLI reference is `assay <command> --help` for `report`, `design`, `ingest`, `certify`, `verify`, `plan`, and `convert`.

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
write_design(design, "audit")          # sheet.csv, key.csv, responses/, RATER_INSTRUCTIONS.md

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

In this toy example the audit is a census of the small `K=2,S=1` stratum (10 labels for 10 traces), so its bound is exactly the observed rate, while the large stratum is sampled 10 of 60 and its bound stays above zero even though every audited trace was marked correct. The full API is exported from `assay`; `assay.plan` and `assay.report` hold the planner and report functions.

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

The JSON record carries the same numbers plus per-stratum counts, bounds, the labels digest, and the keep digest. `docs/certificate-format.md` describes every field and what `assay verify` checks.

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

The population is synthetic, only one configuration is simulated, and the guarantee comes from the proof in `docs/methods.md`; the simulation supports it and shows the cost of exactness. Full output and limitations are in `validation/results/RESULTS.md`.

## What the guarantee assumes

The bounds are exact given the design, and the documentation is explicit about what voids them (see `docs/methods.md`):

- **The audit labels must be correct.** Assay does not model rater error. Two raters with adjudication, a reported kappa, and seeded check items reduce the risk and can flag a rater who is getting items wrong; they do not remove the risk.
- **The sample must follow the design.** Stratified simple random sampling without replacement, independent across strata, with sample sizes fixed before labels are seen. Dropping sampled items based on their content breaks the guarantee. `UNCERTAIN` defaults to wrong for that reason.
- **The verifier verdicts define the pool.** Assay audits correctness among accepted traces. It does not measure the verifier's recall or the quality of rejected traces.
- **The estimand is trace-weighted.** Every accepted trace counts once. Prompt-balanced or token-weighted training is a different quantity.
- **The certificate is about one corpus.** It does not transfer to a new shard, a changed verifier, or a refiltered corpus; the corpus digest catches changes.
- **No guarantee without a certified method.** `plugin` output is a point estimate, marked `certified: null`, and must not be reported as a certificate. The certificate also says nothing about model quality after training.

## Documentation

| Document | Contents |
|---|---|
| `docs/methods.md` | Setting, exact hypergeometric bound and proof, binomial counterexample, simultaneous bounds, one-shot and two-stage rules and proofs, plugin selection, assumptions, seed-based rater checks, planner, validation pointer. |
| `docs/audit-guide.md` | Step by step CLI guide to running an audit, from trace table to verified certificate, with rater rules, seeded checks, and ingestion rules. |
| `docs/certificate-format.md` | Certificate JSON schema, digests, method identifiers, and what `assay verify` checks. |
| `examples/openr1/README.md` | The OpenR1-Math-220k demo, its numbers, proxy label caveat, and provenance. |
| `validation/results/RESULTS.md` | Generated validation report with setup, results, and limitations. |
| `CHANGELOG.md` | Release notes. |

## Development

```
pip install -e ".[dev]"
pytest
ruff check assay tests examples validation
python validation/coverage.py --reps 300   # quick validation run
```

The test suite covers the statistics (including a brute-force coverage check and the binomial counterexample), corpus handling, design and ingestion, certification, verification, planning, reporting, adapters, and the CLI. Contributions are welcome; see `CONTRIBUTING.md`. Security issues: see `SECURITY.md`.

## Citation and license

If you use Assay in research, cite it with the metadata in `CITATION.cff`. Released under the Apache License 2.0; see `LICENSE`.
