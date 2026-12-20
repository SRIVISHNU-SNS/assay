# Assay report

## Corpus

3,781 prompts, 7,562 traces, 6,972 accepted by the verifier (92.2% of traces).

### Traces per prompt (K)

| K | Prompts | Accepted traces |
|---|---|---|
| 2 | 3,781 | 6,972 |

### Strata

| Stratum | Prompts | Accepted traces | Share of accepted | Share of prompts |
|---|---|---|---|---|
| `K=2,S=1` | 590 | 590 | 8.5% | 15.6% |
| `K=2,S=2` | 3,191 | 6,382 | 91.5% | 84.4% |

## Weighting

The same pool looks different depending on how training weights it. Counting every accepted trace once, singleton strata (S = 1) contribute 8.5% of the pool. Prompt balancing gives each prompt's accepted traces weight 1/S, which lifts the singleton share to 15.6%. If the verifier is more often wrong on traces its prompt-mates did not support, prompt balancing moves weight toward the noisier traces.

## Sensitivity without labels

Verifier verdicts alone do not identify the wrong rate: a verifier that accepts more traces falsely looks the same on these files. The table below is a model-based check, not a certificate. It assumes one true positive rate t and one false positive rate f for every trace, and uses only the observed acceptance rate q = 0.922. Under that model the wrong share of the accepted pool is tau = f (t - q) / ((t - f) q).

| false accept f \ true accept t | 0.85 | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|
| 0.01 | n/a | n/a | 0.03% | 0.08% |
| 0.02 | n/a | n/a | 0.07% | 0.15% |
| 0.05 | n/a | n/a | 0.17% | 0.39% |
| 0.10 | n/a | n/a | 0.36% | 0.83% |
| 0.15 | n/a | n/a | 0.57% | 1.32% |
| 0.20 | n/a | n/a | 0.81% | 1.87% |
| 0.30 | n/a | n/a | 1.40% | 3.21% |

For a budget of 5.0%, the implied wrong rate of the whole accepted pool stays within budget as long as the false accept rate is below:

| true accept t | break-even false accept f |
|---|---|
| 0.85 | n/a |
| 0.90 | n/a |
| 0.95 | 59.1% |
| 0.99 | 40.0% |

This says nothing about individual strata. Errors can be concentrated in the singleton strata while the overall pool looks clean, which is the case a gold audit is for.
