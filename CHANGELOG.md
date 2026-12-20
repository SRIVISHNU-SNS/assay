# Changelog

All notable changes to Assay are recorded in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Seeded rater checks: `design_audit(..., seed_items=..., n_seeds=...)` and
  `assay design --seed-items/--n-seeds` shuffle items with known gold labels
  into the blinded sheet under the same blind ids as audit items. When seeds
  are planted, the sheet gains no new columns and the private key gains
  `is_seed` and `seed_gold`; `design.json` records `n_seeds` and a
  `seed_planting` summary. The audit sample is drawn exactly as before, and
  designs without seeds write the same files as before.
- Seed scoring at ingest: `assay ingest` reports a "Seeded rater check"
  section with each rater's accuracy and two-sided 95% Clopper-Pearson
  interval, miss and false-alarm rates with one-sided 95% upper limits, and
  advisory warnings when seeds are missing, counts are small, or the accuracy
  interval is weak. `ingest_labels` reports gain `n_seed_key` and
  `seed_check`; seeded rows are excluded from resolved labels, rater tallies,
  and kappa. Rater instructions note that some items may be consistency
  checks.

## [0.1.0] - 2026-12-20

First public release. The API and the certificate schema may change before
1.0.

### Added

- Corpus layer: loading trace tables from parquet, csv, tsv, jsonl, or json;
  validation of verdicts and ids; stratification by the number of generations
  per prompt (K) and the number accepted by the verifier (S), optionally
  crossed with a group column; a stable corpus digest.
- Blinded audit design: simple random sampling without replacement within
  each stratum, equal, proportional, or square-root allocation with caps at
  the available traces, random blind ids, response files, a private key, and
  rater instructions. A two-stage certification design can draw from the
  traces a pilot rule retained while excluding every pilot trace.
- Label ingestion: one or two raters, optional adjudication, conservative
  handling of `UNCERTAIN`, raw agreement and Cohen's kappa, and digesting of
  resolved labels.
- Exact finite-population bounds: `hypergeom_upper` inverts the
  hypergeometric law of a sample drawn without replacement, with Bonferroni or
  Sidak simultaneous calibration across strata.
- Certified rule selection: threshold rules on S and ranked rules over
  strata, with the largest feasible candidate retained under the budget.
- One-shot certificate: one audit, simultaneous exact bounds, a retained set,
  keep list, and certificate files.
- Two-stage certificate: a pilot audit picks the retained strata, a fresh
  disjoint certification audit bounds them conditional on the pilot, and the
  union bound runs over the retained strata.
- Plugin selection: point-estimate rule selection with no risk guarantee,
  marked as such in every output.
- Independent verification: `verify_certificate` and `assay verify`
  recompute a certificate from the corpus, labels, optional pilot labels, and
  keep list, and report what does not match.
- Audit size planner: finite-population simulation of one-shot and two-stage
  audits under pilot or assumed stratum risks.
- Report generator: corpus summary, stratification and weighting views,
  model-based sensitivity without labels, and audit tables when labels exist.
- OpenR1-Math-220k adapter (`assay convert --format openr1`) and an end to
  end demo on a numeric-decidable slice of shard 0 with proxy labels.
- Monte Carlo validation of the certified rules (`validation/coverage.py`),
  with saved results in `validation/results/`.
- Test suite covering statistics, corpus, audit design and ingestion,
  certification, verification, planning, reporting, adapters, and the CLI.

[Unreleased]: https://github.com/SRIVISHNU-SNS/assay/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SRIVISHNU-SNS/assay/releases/tag/v0.1.0
