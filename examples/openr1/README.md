<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/brand/assay-fullmark-reverse.svg">
    <img src="../../assets/brand/assay-fullmark.svg" alt="Assay" width="170">
  </picture>
</p>

# OpenR1-Math-220k demo

This is an end to end run of Assay on a slice of
[OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k),
a rejection-sampled math reasoning dataset. It exists to show the whole
workflow on real data and what the output looks like. Read the caveat below
before quoting any number from it.

## Read this first: the labels are proxy labels

A certificate's guarantee assumes the audit labels are correct gold labels
from a probability sample. Running an actual human audit is not something a
script can do unattended, so the demo stands in an automated reference
comparison for the rater:

- The demo keeps prompts with `K = 2` generations where every accepted trace
  has a numeric `\boxed{}` final answer and the dataset's reference answer is
  numeric. Everything else in the shard is left out.
- For each sampled trace, `proxy_labels.py` compares the last boxed numeric
  value with the dataset reference under narrow rules (exact rational
  equality, small rounding tolerance for values written with at least two
  decimals, and a factor of 100 for percentages). The trace is labelled
  correct or wrong from that comparison.

So the certificate numbers below are the error rate of that reference
comparison on the decidable slice, treated as if the comparison were gold.
They are not a human estimate of OpenR1-Math-220k's label noise, and they
say nothing about the non-numeric majority of the data. On OpenR1 the
reference answer itself is not always right; algebraically equal answers
written differently (a decimal versus a radical, say) count as wrong here;
and traces whose last boxed value is not a simple number are outside the
slice entirely. A real audit needs human raters on a probability sample of
the whole pool, following `docs/audit-guide.md`.

The numeric comparison follows the reference-answer check used in the PARC
reproducibility artifacts for OpenR1-Math-220k. It was re-implemented for
this demo and is deliberately narrow.

## Running it

```
python examples/openr1/run_demo.py
```

On the first run the script downloads shard 0
(`train-00000-of-00010.parquet`, about 204 MB) into `.cache/openr1/`, converts
it with `assay.adapters.convert_openr1`, and caches the converted traces and
the demo corpus there. Later runs reuse the cache. Use `--shard` to point at
a local copy of the shard, `--cache` to move the cache, or `--out` to write
the results elsewhere. The demo needs the `assay` package importable from
the repository root; `pip install -e .` is enough.

The run takes a minute or so on a laptop once the shard is cached. It ends by
verifying both certificates from the corpus and labels, and fails loudly if
verification does not pass.

## What the run does

1. **Convert.** `convert_openr1` turns each prompt row into traces. A trace
   counts as accepted when Math-Verify or the Llama judge marked it correct,
   which is how the released accepted pool is defined. The shard is cached as
   a trace table.
2. **Slice.** Keeps `K = 2` prompts with at least one accepted trace where
   every accepted trace and the reference are numeric enough for the proxy
   rater. The resulting corpus is reloaded from parquet so it goes through
   the same loader a user would.
3. **Report.** `build_report` writes `corpus_report.md`: strata, weighting,
   and the model-based sensitivity table.
4. **One-shot audit.** `design_audit(..., 400, allocation="proportional",
   seed=2026)` draws a blinded sheet. The demo "rates" it by reading only
   `sheet.csv` and `responses/<blind_id>.txt` (the reference is in the sheet,
   as it would be for a human rater), writes a filled sheet, and resolves it
   with `ingest_labels`. Then `run_oneshot` certifies with `--rule threshold`,
   budget 5%, delta 0.10, Bonferroni.
5. **Two-stage audit.** A 150 label pilot (`allocation="equal"`, seed 2027)
   is labelled the same way. The pilot plugin rule picks the strata to keep;
   `design_audit(..., 600, allocation="equal", seed=2028, target_keys=...,
   exclude_trace_ids=...)` draws the certification sample from the remaining
   traces of those strata, and `run_twostage` certifies the pilot's set.
6. **Plan.** `plan_audit` simulates one-shot audits of 200, 400, 800, and
   1,200 labels under the stratum risks estimated from the pilot labels
   (`plan.md`), with a 90% kept-share target.

## Results from the committed run

Committed outputs in `results/` come from this run. Corpus digest
`sha256:eef64aea6fa93319bf68d53b49f940463c26c486215f8fa52d46dfd849a50b94`:
3,781 prompts, 7,562 traces, 6,972 accepted, in two strata,
`K=2,S=1` with 590 accepted traces and `K=2,S=2` with 6,382.

**One-shot** (`results/oneshot/`): 400 labels (34 in `K=2,S=1`, 366 in
`K=2,S=2`), of which 17 were proxy-wrong. Certified. Retains `K=2,S=2` only:
6,382 traces (91.5% of accepted). Estimated wrong rate 2.59%, upper bound
4.20% against the 5% budget. Per stratum: `K=2,S=1` 8 wrong in 34 labels,
rate 23.53%, bound 37.97%; `K=2,S=2` 9 wrong in 366, rate 2.46%, bound 4.20%.
The singleton stratum is far too noisy to keep under this budget.

**Two-stage** (`results/twostage/`): pilot of 150 labels (75 per stratum, 7
proxy-wrong: 5 in `K=2,S=1`, 2 in `K=2,S=2`) gives a pilot estimate of 3.62%
and picks `S >= 1`, both strata. The fresh certification audit of 600 labels
(300 per stratum, 42 proxy-wrong: 36 and 6) certifies the whole pool: 6,972
traces (100%), estimated wrong rate 3.00%, upper bound 4.63%. Stratum bounds:
`K=2,S=1` 13.22%, `K=2,S=2` 3.84%.

The two procedures answer different questions on the same pool. With 400
labels, one-shot can certify the clean stratum but not the mixed pool, so it
drops the 8.5% of accepted traces that carry most of the errors. The
two-stage audit spends 150 labels to learn that keeping everything is
plausible, then 600 fresh labels to certify that choice, and keeps all 6,972
traces within the same 5% budget.

**Plan** (`results/plan.md`), from the pilot's stratum estimates (7.29% for
`K=2,S=1`, 3.29% for `K=2,S=2`): probability of certification is 27% at 200
labels, 46% at 400, 79% at 800, and 92% at 1,200. The smallest size in the
grid that reaches an 80% chance of keeping at least 90% of the pool is 1,200
labels. These are simulations under assumed risks, not guarantees.

## Files

| Path | Contents |
|---|---|
| `run_demo.py` | The walkthrough script. |
| `proxy_labels.py` | The automated reference comparison used as the stand-in rater. |
| `results/summary.json` | Machine readable summary of the run. |
| `results/corpus_report.md` | Report on the demo corpus before labels. |
| `results/plan.md` | Simulated audit sizes from the pilot labels. |
| `results/oneshot/` | `certificate.json`, `certificate.md`, `labels.csv`, `keep.csv`. |
| `results/twostage/` | `certificate.json`, `certificate.md`, `labels.csv` (certification), `pilot_labels.csv`, `keep.csv`. |

`certificate.json` and `certificate.md` carry the method names `oneshot_cp`
and `twostage_cp`; the bounds are exact hypergeometric bounds, as described
in `docs/methods.md`. The blinded design directories (`sheet.csv`, `key.csv`,
`responses/`, filled sheets) are regenerated under `.cache/openr1/designs/`
and are not committed, because they are large and reproducible from the
recorded seeds.
