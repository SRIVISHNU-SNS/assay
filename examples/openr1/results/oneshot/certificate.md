# Assay certificate

- Corpus: 3,781 prompts, 7,562 traces, 6,972 accepted by the verifier
- Corpus digest: `sha256:eef64aea6fa93319bf68d53b49f940463c26c486215f8fa52d46dfd849a50b94`
- Method: `oneshot_cp`
- Budget: 5.00% wrong traces in the retained pool
- Confidence: 90% (delta = 0.1)
- Rule family: threshold
- Retained: 6,382 accepted traces (91.5%) from 1 strata
- Estimated wrong rate in the retained pool: 2.59%
- Upper bound on the wrong rate of the retained pool: 4.20%
- Labels digest: `sha256:7face39e24b57d3344b8b5d8007f4f948aa1d3640e87d340f3f31250c78be6e5`

## What this certifies

With probability at least 0.90, at most 4.20% of the retained traces are wrong (the budget was 5.00%). The guarantee covers the pool actually kept from this corpus. It rests on two assumptions: the audit labels are correct gold labels, and they were collected on a probability sample of each stratum (as `assay design` draws) independently of the verifier's verdict.

## Decision rule: keep strata with S >= 2

Retained strata: `K=2,S=2`

## Strata

| Stratum | Weight | Audited | Wrong | Rate | Upper bound |
|---|---|---|---|---|---|
| K=2,S=1 | 590 | 34 | 8 | 23.53% | 37.97% |
| K=2,S=2 | 6,382 | 366 | 9 | 2.46% | 4.20% |

Produced by assay 0.1.0.
