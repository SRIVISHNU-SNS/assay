# Recheck validation

This is a Monte Carlo check, not a proof. The fixed population has three accepted strata with known true gold labels. Each replicate draws a 180-label stratified audit; the recheck run also draws 90 audited labels as a fresh within-stratum SRSWOR recheck and spends 50% of delta on label-error bounds. In the `label_errors` setting the audit mislabels 10%, 4%, and 7% of the traces in the three strata; in the `gold_labels` setting every audit label is true gold. A violation is a certified result whose reported upper bound is below the true wrong rate of the pool it retained.

Budget: 20.0%; delta: 0.1; replicates per setting: 500.

## Setting: `label_errors`

| Method | Certified | Violations (per replicate) | Violations among certified | Mean bound |
| --- | ---: | ---: | ---: | ---: |
| Plain audit (assumes gold labels) | 500 / 500 (100.0%) | 101 (20.20%) | 20.20% | 8.70% |
| Audit + recheck | 45 / 500 (9.0%) | 0 (0.00%) | 0.00% | 18.45% |

## Setting: `gold_labels`

| Method | Certified | Violations (per replicate) | Violations among certified | Mean bound |
| --- | ---: | ---: | ---: | ---: |
| Plain audit (assumes gold labels) | 500 / 500 (100.0%) | 1 (0.20%) | 0.20% | 13.37% |
| Audit + recheck | 295 / 500 (59.0%) | 0 (0.00%) | 0.00% | 18.77% |

## What this shows and does not show

- Violations are counted over all replicates; the nominal guarantee makes the probability of a certified result whose bound misses the truth at most delta.
- With noisy audit labels the plain audit can be optimistic and violate its claimed bound; spending part of delta on recheck bounds restores coverage while widening bounds and lowering the certification rate.
- When labels are already gold, the recheck still costs some bound width and certification power because delta is split; it is insurance against label error, not a free improvement.
- The simulation assumes the recheck labels are correct and the recheck sample is drawn independently of the audit labels; a biased recheck voids the guarantee.
