# Audit size plan

Method `certified`, budget 5.0%, confidence 90%, 2,000 simulated audits per row, target kept share 90%. Simulated under the assumed stratum risks below, rounded to whole wrong traces per stratum and sampled without replacement. The real audit is what produces a guarantee.

| Labels | Pilot | Cert | P(certified) | P(kept >= target) | E[kept share] | E[kept share when certified] | E[wrong rate when certified] | P(violation) |
|---|---|---|---|---|---|---|---|---|
| 200 | - | - | 27% | 27% | 25.2% | 92.2% | 3.32% | 0.0% |
| 400 | - | - | 46% | 46% | 42.9% | 94.1% | 3.39% | 0.0% |
| 800 | - | - | 79% | 79% | 74.9% | 95.2% | 3.44% | 0.0% |
| 1,200 | - | - | 92% | 92% | 88.6% | 96.8% | 3.50% | 0.0% |

## Assumed stratum risks

| Stratum | Weight | Assumed wrong rate |
|---|---|---|
| K=2,S=1 | 590 | 7.29% |
| K=2,S=2 | 6,382 | 3.29% |

P(violation) is the share of simulated audits where a certified non-empty set had a true wrong rate above the budget. Expect it to sit below delta, not equal to it: exact bounds are conservative. If the pilot estimates are off, every column shifts; treat this table as a sample size guide and confirm with the audit itself.

Smallest size in this grid reaching at least 80% probability of keeping 90% of the pool: 1,200 labels.
