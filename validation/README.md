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
