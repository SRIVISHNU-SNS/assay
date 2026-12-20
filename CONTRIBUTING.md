<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/assay-fullmark-reverse.svg">
    <img src="assets/brand/assay-fullmark.svg" alt="Assay" width="170">
  </picture>
</p>

# Contributing to Assay

Thanks for considering a contribution. Assay makes statistical claims about
data curation, so contributions are judged on two things above all: whether
the claims are correct, and whether the documentation states their limits
honestly.

## Development setup

Python 3.10 or newer is required.

```
git clone https://github.com/SRIVISHNU-SNS/assay.git
cd assay
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check assay tests examples validation
```

The test suite is fast and does not touch the network. The optional
validation scripts take a few minutes:

```
python validation/coverage.py --reps 300
python validation/judge.py --reps 300
```

## What a pull request should include

- A focused change. Refactors and behavior changes are easier to review in
  separate pull requests.
- Tests for new behavior and for fixed bugs. Statistical code should have a
  test that checks the property being claimed, not only that a function
  runs. `tests/test_stats.py` has examples for the bounds, including a
  brute-force coverage check over small populations.
- Documentation updates when the behavior, the CLI, the certificate schema,
  or the assumptions change. `docs/methods.md` is the reference for anything
  that affects a guarantee; `docs/certificate-format.md` for anything that
  affects the JSON record.
- Passing `pytest` and `ruff check assay tests examples validation` on Python
  3.10 through 3.13. CI runs the same commands.

## Ground rules for statistical changes

- **A guarantee needs a proof.** Any new bound, relaxation, or selection rule
  must come with a written argument in `docs/methods.md` showing the coverage
  statement holds for every fixed population, not only in simulation. Tests
  and simulations support the proof; they do not replace it.
- **Be precise about assumptions.** Say what is conditioned on, what is
  treated as fixed, and what randomizes. If a method needs independence,
  finite-population sampling, or correct labels, write that where a user will
  see it.
- **No inflated claims.** A point estimate is not a certificate. Do not
  describe approximate or plug-in numbers as bounds, and do not describe the
  demo's proxy labels as human gold labels. Outputs without a guarantee must
  say so in the JSON, the markdown, and the docs.
- **Keep the exact bound.** Certificate bounds use `hypergeom_upper`.
  Binomial limits are not universally conservative under sampling without
  replacement; see `docs/methods.md` for the counterexample.

## Adding a dataset adapter

Adapters convert a dataset layout into the trace table described in
`docs/audit-guide.md`. An adapter should:

- produce `trace_id`, `prompt_id`, and a binary `verdict`, plus any of
  `group`, `problem`, `reference`, and `response` that the dataset has;
- state in its docstring how the verdict is defined from the dataset's own
  fields, because the accepted pool is defined by that verdict;
- never fill in `K` or `S`; the corpus layer derives them;
- have tests with a small in-memory fixture, and a note in the README about
  what the adapter assumes.

## Adding a method or a rule family

New certification methods belong in `assay/certify.py` or
`assay/certificate.py`, need a new `method` identifier in the certificate
schema, must round-trip through `verify_certificate`, and need tests for
certified, uncertified, and degenerate cases (no labels, empty strata,
budget failures). Update `docs/certificate-format.md` and `docs/methods.md`
in the same pull request.

## Reporting bugs and asking questions

Use the issue templates. For bugs in a certificate or a bound, include the
smallest corpus and labels that reproduce the problem, the command or code
that produced it, and the Assay version. Do not attach private data; a
synthetic trace table is almost always enough.

## Code style

- `ruff check assay tests examples validation` must pass.
- Public functions have docstrings that state what is assumed and what is
  returned. Comments explain why, not what.
- Prefer clear code over clever code, and keep the dependency list short.
- CLI output should be readable as plain text, since people paste it into
  issues and reports.

By contributing, you agree that your contributions are licensed under the
Apache License 2.0.
