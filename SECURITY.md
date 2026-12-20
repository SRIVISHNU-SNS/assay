<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/assay-fullmark-reverse.svg">
    <img src="assets/brand/assay-fullmark.svg" alt="Assay" width="160">
  </picture>
</p>

# Security policy

## Supported versions

Assay is at 0.1.x. Security fixes are made on `main` and included in the next
release.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's private
vulnerability reporting on this repository (the **Security** tab, then
**Report a vulnerability**). If that form is not available to you, open a
regular issue that describes the kind of problem without including
sensitive details, and the maintainer will follow up with a private channel.
Expect an initial response within a week.

## What counts as a security issue here

Assay is an offline library and command line tool. It has no server, no
authentication, and no network code; the only file it downloads is the demo
shard, and only when `examples/openr1/run_demo.py` is run without a local
copy. The parts that matter for integrity are:

- **Certificate verification.** `verify_certificate` and `assay verify`
  recompute a certificate from the corpus, the labels, the optional pilot
  labels, and `keep.csv`. A way to make a certificate pass verification when
  it does not match the recomputation, or to make verification crash instead
  of reporting a problem, is a security relevant bug. Note that verification
  cannot show the labels are correct or that the sample was drawn as
  claimed; those assumptions are documented and are not vulnerabilities.
- **Blinding in audit design.** `assay design` puts random blind ids in
  `sheet.csv` and keeps the real ids and strata in `key.csv`. If a sheet,
  response file name, row order, or other output leaks the real ids, the
  strata, or the verifier verdicts, that defeats blinding and should be
  reported.
- **Untrusted input files.** Corpus tables, label files, certificates, and
  rater sheets are parsed as data. Code execution, path traversal when writing
  design outputs or responses, or similar behavior triggered by a crafted
  input file is a vulnerability.
- **Dependency issues.** Report them if they affect Assay in a way a user
  would need to act on.

Statistical questions, disagreements about what a bound means, or requests
to weaken an assumption are not security issues; open an issue for those.
