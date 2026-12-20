# Assay certificate

- Corpus: 3,781 prompts, 7,562 traces, 6,972 accepted by the verifier
- Corpus digest: `sha256:eef64aea6fa93319bf68d53b49f940463c26c486215f8fa52d46dfd849a50b94`
- Method: `twostage_cp`
- Budget: 5.00% wrong traces in the retained pool
- Confidence: 90% (delta = 0.1)
- Rule family: threshold
- Retained: 6,972 accepted traces (100.0%) from 2 strata
- Estimated wrong rate in the retained pool: 3.00%
- Upper bound on the wrong rate of the retained pool: 4.63%
- Labels digest: `sha256:7f834aed2d1aeabc6d2d75eb674208c793afccc0d7cd5a3c32f736f9d67012d9`

## What this certifies

With probability at least 0.90, at most 4.63% of the retained traces are wrong (the budget was 5.00%). The retained set was chosen by the pilot audit before the certification labels were drawn, and the certification labels are correct gold labels on a fresh sample of the traces in the retained strata that were not in the pilot.

## Pilot audit

- Pilot labels: 150 (digest `sha256:b3dd7127e43c89f5de6179e128c3790d23c6fb5cd81d02e85a5d60af1a3ed0af`)
- Pilot estimated wrong rate of the proposed set: 3.62%
- Pilot rule: keep strata with S >= 1

## Decision rule: keep strata with S >= 1

Retained strata: `K=2,S=1`, `K=2,S=2`

## Strata

| Stratum | Weight | Pilot n | Pilot wrong | Cert n | Cert wrong | Upper bound |
|---|---|---|---|---|---|---|
| K=2,S=1 | 590 | 75 | 5 | 300 | 36 | 13.22% |
| K=2,S=2 | 6,382 | 75 | 2 | 300 | 6 | 3.84% |

Produced by assay 0.1.0.
