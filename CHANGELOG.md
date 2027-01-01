# Changelog

All notable changes to Assay are recorded in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Label-error recheck for one-shot and sequential certified audits (`assay recheck`, `--recheck-labels`, `--recheck-share`, `run_oneshot(..., recheck_labels=..., recheck_share=0.5)`, and `run_sequential(..., recheck_labels=..., recheck_share=0.5)`). A fresh blinded SRSWOR recheck within each stratum bounds how many audit labels could be wrong with an exact hypergeometric bound; each stratum's wrong count is adjusted upward by that bound, and `delta` is split between label-error and audit-sampling bounds with a union bound over both sides and strata. Sequential audits keep the recheck design blinded with no look column: each recheck trace maps to its original audit label's look, look `k` uses cumulative recheck disagreements among original labels with look at most `k`, and the per-look risk budget `delta / looks` is split between the audit and recheck sides. Certificates gain an optional top-level `recheck` block and per-stratum recheck fields, sequential history rows gain cumulative `n_rechecked`, `n_mismatches`, and `recheck_strata` fields, proof packs embed `recheck_labels.csv`, and `assay verify` requires matching recheck labels for a rechecked certificate and rejects them for unsupported methods. Supported for `oneshot_cp` and `sequential_cp`, and composes with judge screening.

- Sequential certified audits with early stopping (`method="sequential_cp"`). Pre-register `K` looks with `assay design --looks K`; labels are split into nested batches carried in the private key's `look` column. Each look spends `delta/K` with simultaneous exact bounds over strata; a union bound over looks and strata preserves the exact `1-delta` guarantee. The procedure stops at the first certifying look, saving labels when the audit is already clean early while preserving the guarantee.

- Portable one-file proof packs (`proof.assay`, schema `assay.proof/v1`). `assay certify` auto-writes `out/proof.assay`; it embeds a minimal canonical corpus, labels/pilot/judge data, certificate JSON/MD, keep list, and manifest with SHA-256 of every member. `assay verify proof.assay` verifies offline with no separate corpus, labels, or judge file.

- Offline self-contained rater web app (`rater.html`). Every design writes `rater.html`, a single-page browser app shown by double-clicking. It displays one blinded item at a time with keyboard shortcuts (`1` correct, `0` wrong, `U` uncertain, arrows/`J`/`K` to move), saves progress in `localStorage`, and exports a `sheet.csv` that `assay ingest` accepts unchanged. The page contains only blind ids/prompts/references/responses—no key, stratum, real trace id, or look assignment.

- Automatic column detection. Tables that use common column aliases such as `question_id`, `correct`, `source`, `question`, `answer`, `generation` load without hand-written column flags via `detect_columns` and `--auto-columns`. Studio always uses this detection; the default loader still requires canonical names.

### Changed

- Studio design step adds `--looks` UI and writes `rater.html` with every design.

### Fixed

- Manifest hash checks now also detect when `labels.csv` content size changes in-place without updating the manifest (previously only SHA-256 mismatches were caught).
- `verify_proof_pack` error messages now consistently mention `SHA-256` for size and hash mismatches, and `manifest` for missing/extra files.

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
  with saved results in `validation/results/`. A label-error recheck validation
  (`validation/recheck.py`) reports noisy-label and gold-label coverage in
  `validation/results/RECHECK_RESULTS.md`.
- Test suite covering statistics, corpus, audit design and ingestion,
  certification, verification, planning, reporting, adapters, and the CLI.

[Unreleased]: https://github.com/SRIVISHNU-SNS/assay/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SRIVISHNU-SNS/assay/releases/tag/v0.1.0
