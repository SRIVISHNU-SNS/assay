<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/brand/assay-fullmark-reverse.svg">
    <img src="../assets/brand/assay-fullmark.svg" alt="Assay" width="170">
  </picture>
</p>

# Validation

`coverage.py` is a Monte Carlo check of the certified one-shot and two-stage
rules on a fixed finite population whose gold labels are known. It is
evidence about how the implementation behaves in one concrete setting, not a
replacement for the proof in `docs/methods.md`.

```
python validation/coverage.py                 # 3,000 replicates, about 10 minutes
python validation/coverage.py --reps 500      # quicker run
```

The script builds a synthetic corpus with four strata and known wrong counts,
then repeats the full procedure with fresh seeds: draw a blinded design with
`design_audit`, resolve labels from the gold table, run `run_oneshot` and
`run_twostage`, and compare each certificate's upper bound and the budget
with the true wrong rate of the pool it retained. It also runs the plugin
rule on the same labels as a comparator, checks the binomial counterexample
from `docs/methods.md`, and writes:

- `results/results.json`: all numbers;
- `results/RESULTS.md`: a generated report with the setup, the results, and
  the limitations.

The committed `results/` come from the default 3,000 replicate run. See
`results/RESULTS.md` for the numbers and what they do and do not show.

`judge.py` is a Monte Carlo check of judge screening on a fixed synthetic
population. Three judges of known behavior (useful, uninformative, and
adversarial) label every accepted trace once from a fixed seed, before any
audit sample is drawn; the script then repeats the certified one-shot audit on
each judge's clean pool and compares the certificate's bound and the budget
with the true wrong rate of the clean pool it retained, alongside an
unscreened audit with the same label budget.

```
python validation/judge.py                    # 1,000 replicates, about 5 minutes
python validation/judge.py --reps 50          # quicker run
```

It writes `results/judge_results.json` and `results/JUDGE_RESULTS.md`. The
committed judge results come from the default 1,000-replicate run; see
`results/JUDGE_RESULTS.md` for the numbers and limitations.

`recheck.py` is a Monte Carlo check of label-error protection for the one-shot
certified audit. It builds a fixed three-stratum population with known true
gold labels and, for each replicate, draws a 180-label stratified audit and
(for the recheck arm) a fresh 90-label within-stratum SRSWOR recheck, spending
50% of `delta` on label-error bounds. Two settings are run: `label_errors`,
where the audit mislabels 10%, 4%, and 7% of traces in the three strata, and
`gold_labels`, where every audit label is true gold. The script compares the
plain audit with the recheck-adjusted audit on bound coverage, certification
rate, and mean bound.

```
python validation/recheck.py                  # 500 replicates per setting
python validation/recheck.py --reps 100       # quicker run
```

It writes `results/recheck_results.json` and `results/RECHECK_RESULTS.md`. The
committed recheck results come from the default 500-replicate run; see
`results/RECHECK_RESULTS.md` for the numbers and limitations. The simulation
assumes the recheck sample is independent of the audit labels and the recheck
labels are correct.
