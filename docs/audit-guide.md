# Running a gold audit

This guide walks through a complete audit with the command line, from a trace
table to a verified certificate. The short version is:

```
report -> plan -> design -> label -> ingest -> certify -> verify
```

The commands below use a file called `corpus.parquet`. Any table format
parquet, csv, tsv, jsonl, or json, works for every command that takes a
corpus. Python equivalents live in `assay.corpus`, `assay.audit`,
`assay.certificate`, and `assay.plan`.

## 1. Build the trace table

A trace table has one row per generated trace:

| Column | Required | Meaning |
|---|---|---|
| `trace_id` | recommended | Unique id. `load_traces` and the CLI generate `<prompt_id>#<position>` in file order when the column is absent; `build_corpus` expects the column. |
| `prompt_id` | yes | Prompt the trace answers. |
| `verdict` | yes | Verifier verdict: `1`/`0`, `true`/`false`, `accepted`/`rejected`, or similar. |
| `group` | no | Dataset or source name. Strata become `(group, K, S)` when present. |
| `problem`, `reference`, `response` | no | Text columns copied into audit sheets. |

`K` (traces per prompt) and `S` (accepted traces per prompt) are computed
from the rows; do not supply them. Traces with a false verdict remain in the
table but never enter a stratum or an audit. Every accepted trace is one unit
of the pool.

For OpenR1-Math-220k parquet shards:

```
assay convert --format openr1 --input train-00000-of-00010.parquet --out corpus.parquet
```

`assay report corpus.parquet` prints a corpus summary: strata by `(K, S)`,
the trace-weighted and prompt-balanced views, and a model-based sensitivity
table. With `--labels` it adds the audit tables. Reading it before spending
money on labels is worthwhile: it shows which strata exist and how much
weight the singleton strata carry.

## 2. Decide on a budget and a sample size

The budget is the largest wrong share of the retained pool you are willing to
accept. The confidence is `1 - delta`; delta is the probability that the
certificate's bound fails, typically 0.05 or 0.10.

`assay plan` simulates audits under assumed wrong rates and reports the
probability of certifying and the expected kept share for each size:

```
assay plan corpus.parquet --assume-risk 0.05 --budget 0.05 --delta 0.10 \
    --sizes 200,400,800,1200
```

Once a small pilot exists, its labels give better assumed rates:

```
assay plan corpus.parquet --labels pilot_labels.csv --budget 0.05 --delta 0.10 \
    --sizes 200,400,800,1200 --method twostage
```

The plan is only as good as its assumptions. A clean pilot makes it
optimistic; a plan is a sample size guide, not a guarantee. The guarantee
comes from the audit itself.

## 3. Draw the audit design

```
assay design corpus.parquet --n 400 --allocation proportional --seed 2026 --out audit/main
```

`design` writes into `audit/main`:

| File | Audience | Contents |
|---|---|---|
| `sheet.csv` | rater | `trace_id` (an 8 character random blind id), `problem`, `reference`, `response_tail`, `response_file`, and empty `rater_label`, `confidence`, `notes` columns. |
| `responses/<blind_id>.txt` | rater | Full response text for each sampled item. |
| `RATER_INSTRUCTIONS.md` | rater | Label definitions and judging rules. |
| `key.csv` | organizer only | Real `trace_id`, `blind_id`, `prompt_id`, optional `group`, `K`, `S`, `stratum`, plus `is_seed` and `seed_gold` when seed items are planted. Never send this to raters. |
| `design.json` | organizer | Stage, corpus digest, seed, allocation, `n_sampled` audit items, `n_seeds`, a `seed_planting` summary when seeds are used, and per-stratum weights, available traces, and allocated counts. |

Sampling is a simple random sample without replacement of accepted traces
within each stratum, independent across strata. `--allocation` picks how the
total `n` is split: `equal` (remainder to the largest strata),
`proportional` (remainder by largest fractional part, at least one per
stratum when `n` is at least the number of strata), or `sqrt`. Sample sizes
are capped at the number of traces available; if the requested total cannot
be placed, the design samples everything it can and records the shortfall in
`design.json`.

Blinding is not cosmetic. The sheet shows a random id and the problem text,
never `K`, `S`, the group, or the verifier verdict. The response tail shown
in the sheet is the last 3000 characters by default (`--response-tail`);
the full text is always in `responses/`. If your trace table has no
`response` column the sheet has no response columns and the rater sees only
what you carried into the table.

Seeds are recorded so a design can be reproduced. Using a seed fixed in
advance is fine; drawing traces by hand or re-drawing until the sample looks
a certain way is not.

### Checking the raters with seed items

A label can be wrong, and the certificate has no way to see it. One cheap
check is to plant items whose gold label you already know and see whether
the rater gets them right. Put them in a table with `problem`, `response`,
and `gold` columns (`1` correct, `0` wrong) and optionally `reference`:

```
assay design corpus.parquet --n 400 --allocation proportional --seed 2026 \
    --seed-items seeds.parquet --n-seeds 40 --out audit/main
```

The seed rows are drawn without replacement from the seed table (all of them
when `--n-seeds` is omitted), shuffled together with the audit sample, and
given the same kind of random blind id, so the rater cannot tell them from
audit items. The sheet is longer than `--n` by the number of seeds planted:
budget the rater's time for 440 rows above, not 400. The audit sample itself
is drawn exactly as it would be without seeds, and seed labels never enter
the resolved labels file or a certificate.

Things to know when building a seed table:

- The seed pool is a test set, not a random sample of the corpus. If the
  seeds are much easier or harder than the audit items, the accuracy numbers
  will not transfer. Building seeds from held-out rows of the same dataset,
  with a similar stratum mix to the audit, makes the check more informative.
- Cover both classes. Misses (a wrong item marked correct) and false alarms
  (a correct item marked wrong) are reported separately because they affect a
  risk bound in opposite directions. A pool with no wrong seeds cannot detect
  a rater who waves wrong answers through.
- A useful check needs enough seeds to say something. With 40 perfectly
  labeled seeds the 95% lower limit of accuracy is about 0.91; with 10 it is
  about 0.69, and `ingest` warns about that. `ingest` also warns when fewer
  than five wrong seeds or fewer than five correct seeds were scored.
- Do not reuse sheets from an earlier audit as seeds. A rater who recognizes
  an item may remember the answer, and the check would flatter them.

## 4. Collect labels

For a certificate that will be used in a paper or a public claim, use two
independent raters and adjudicate the disagreements. Give each rater only
`sheet.csv`, `responses/`, and `RATER_INSTRUCTIONS.md`. A few rules that
matter for the statistics:

- Every sampled item needs a label. A rater may write `UNCERTAIN`, but it
  should be rare; persistent uncertainty is what adjudication is for.
- Do not drop items because they are hard, ambiguous, or long. Dropping
  items based on their content breaks the probability sample.
- Do not judge with knowledge of the verifier's verdict or of the other
  rater's label. Guessing what the verifier said biases the audit toward
  agreement with it.
- Keep the returned sheets unchanged. `assay ingest` reads them as CSV.

The `RATER_INSTRUCTIONS.md` file states these points for raters and defines
the labels: `1` when the response's final answer is correct, `0` when it is
wrong, missing, or contradictory, `UNCERTAIN` when the problem and response
genuinely do not settle it. The wording targets answer correctness for math
traces; edit the sheet instructions if your audit judges something else, and
record your rubric alongside the certificate.

## 5. Resolve the sheets

One rater:

```
assay ingest --key audit/main/key.csv --rater-a audit/main/rater_a.csv \
    --uncertain-as wrong --out audit/main/labels.csv
```

Two raters with adjudication:

```
assay ingest --key audit/main/key.csv \
    --rater-a audit/main/rater_a.csv --rater-b audit/main/rater_b.csv \
    --adjudication audit/main/adjudicated.csv \
    --uncertain-as wrong --out audit/main/labels.csv
```

`ingest` maps blind ids back to real trace ids, so blind and real ids are
both accepted in the adjudication sheet. Rater sheets need `trace_id` and
`rater_label` columns (filled in on a copy of `sheet.csv`); the adjudication
sheet needs `trace_id` and `adjudicated_label`. The resolved labels file has
`trace_id`, `gold` (`1` correct, `0` wrong), and `source`. `ingest` prints a report
with counts by source, both raters' label tallies, raw agreement, and
Cohen's kappa when there are two raters. A pilot kappa below roughly 0.6 is
a signal to fix the rubric or retrain raters before paying for the main
audit.

Behaviour worth knowing:

- `--uncertain-as wrong` (the default) counts `UNCERTAIN` as wrong. For a
  bound on the wrong rate this is the conservative choice, and it keeps the
  sample intact. `--uncertain-as correct` treats it as correct;
  `--uncertain-as exclude` leaves it unresolved.
- Unresolved items (both raters blank, uncertain left unresolved, or a
  disagreement without adjudication) cause `ingest` to fail with a list of
  the affected items. Fix them with adjudication and run it again. Passing
  `--allow-unresolved` drops them and counts them, but exclusions can depend
  on the response, so the resulting bound at best describes the pool minus
  the excluded items. Prefer adjudication.
- `--uncertain-as` is applied before two raters are compared. With the
  default `wrong`, an `UNCERTAIN` from one rater becomes a `0`, so it agrees
  with a `0` from the other rater and conflicts with a `1`. With `exclude`,
  an `UNCERTAIN` counts as unresolved for that rater, so the other rater's
  definite label is used when there is one. With two raters, an item is
  resolved by adjudication when present, otherwise by agreement, otherwise
  by whichever rater has a usable label when only one does. Check the
  report's `sources` counts to see where labels came from. Adjudicating
  every item where either rater wrote `UNCERTAIN` avoids the question.

If the key contains seed rows (`is_seed` = 1), the ingest report also has a
"Seeded rater check" section. For each rater it reports:

- **Accuracy**: share of scored seeds given their gold label, with a
  two-sided 95% Clopper-Pearson interval.
- **Miss rate**: share of scored wrong seeds labeled `1`, with a one-sided
  95% upper limit. This is the error that lets wrong traces into a retained
  pool.
- **False-alarm rate**: share of scored correct seeds labeled `0`, with a
  one-sided 95% upper limit. This is the error that makes an audit look worse
  than the data is.

`UNCERTAIN` on a seed is handled by `--uncertain-as` first: with the default
`wrong` it is scored as `0`, with `correct` as `1`, and with `exclude` it is
left out of scoring. A blank or omitted seed counts as missing. Neither one
stops `ingest`; the report warns and scores the seeds that remain. Seeds
count toward neither the audit tallies nor kappa, and never appear in
`labels.csv`. The check is advisory: it tells you whether the labels feeding
your certificate look trustworthy, but Assay does not adjust the certificate
for rater error, and a good seed score does not prove the audit labels are
right.

## 6. Certify

One-shot, a single audit of 400 labels:

```
assay certify corpus.parquet --labels audit/main/labels.csv \
    --method certified --rule threshold --budget 0.05 --delta 0.10 \
    --simultaneous bonferroni --out results/oneshot
```

The one-shot procedure computes an exact one-sided bound `U_s` for every
stratum (spending `delta / m` per stratum with Bonferroni, or the Sidak
level), then keeps the largest candidate set under the budget. With
`--rule threshold` the candidates are `S >= s0` for each distinct `S` in the
corpus; with `--rule ranked` they are prefixes of the strata sorted by their
upper bound, cleanest first. Nothing is retained if no candidate fits.

Two-stage, for when a cheap pilot should decide what deserves certification:

```
# 6a. Pilot audit: label it, then pick the proposed set with the plugin rule.
assay certify corpus.parquet --labels pilot/pilot_labels.csv \
    --method plugin --rule threshold --budget 0.05 --delta 0.10 --out pilot/selection

# 6b. Certification audit: fresh traces only in the strata the pilot kept,
#     excluding every pilot trace.
assay design corpus.parquet --n 600 --allocation equal --seed 2028 --for-cert \
    --pilot-labels pilot/pilot_labels.csv --budget 0.05 --rule threshold \
    --out audit/certification

# 6c. Label audit/certification, ingest it, then certify.
assay certify corpus.parquet --method twostage \
    --pilot-labels pilot/pilot_labels.csv \
    --labels audit/certification/labels.csv \
    --rule threshold --budget 0.05 --delta 0.10 --out results/twostage
```

`--for-cert` recomputes the pilot rule from `--pilot-labels` and `--budget`
so both sides use the same rule family and budget; it refuses to draw a
design if the pilot kept nothing. The certification design samples from the
traces left after removing every pilot trace, and records the pilot labels
digest, the pilot rule, and the pilot's retained strata in `design.json`.
The two-stage certificate uses the pilot counts as known and bounds the
unseen remainder of each retained stratum at level `delta / |G*|`. The
`plugin` output from step 6a is not a certificate; it is the pilot rule.

`--method plugin` on a single audit is available for exploratory looks at a
dataset. It reports point estimates, sets `certified` to `null`, and carries
no guarantee.

## 7. Check the result and verify it

`results/oneshot/certificate.md` is the human summary; `certificate.json`
and `keep.csv` are the artifacts to publish alongside the data. Anyone with
the corpus and labels can recompute the certificate:

```
assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv --keep results/oneshot/keep.csv
```

For a two-stage certificate add `--pilot-labels pilot/pilot_labels.csv`.
`verify` exits non-zero if anything does not match. See
`docs/certificate-format.md` for the fields and what is checked.

To build a training set, join `keep.csv` on `trace_id` and keep the rows with
`keep == 1`. `keep.csv` lists every accepted trace of the corpus with a 0 or
1, not only the retained ones.

## 8. Things that void the guarantee

The bound is only as good as the audit behind it. In particular:

- **Hand-picked or convenience samples.** The math is exact for stratified
  simple random sampling without replacement. A sample chosen by a human,
  or one drawn with a different scheme, has no guarantee.
- **Deviating from the drawn sample.** Label every item on the sheet. If an
  item is dropped for being unjudgeable, the remaining set is no longer the
  probability sample; the certificate at best covers the pool minus those
  items.
- **Leaking verifier verdicts or strata to raters.** Blinding is there to
  keep the labels independent of the verifier's verdict, which defines the
  pool.
- **Wrong labels.** Rater errors shift the audited wrong rate in whichever
  direction they happen to go. Two raters, adjudication, a reported kappa,
  and seeded check items reduce the risk and help you notice a problem;
  Assay does not model rater error away, and a seeded check is only as
  informative as the seeds resemble the audit items.
- **Changing the corpus.** Adding, removing, re-filtering, or re-scoring
  traces changes the pool the certificate is about. Certify the corpus you
  will train on.
- **Changing the weighting.** The certificate covers each accepted trace
  once. Prompt-balanced or token-weighted training is a different quantity.
- **Reusing the same labels for selection and certification outside the
  two-stage method.** Both certified methods account for their own
  selection; ad hoc looks at the labels followed by a different rule do not.

The full statement of assumptions and proofs is in `docs/methods.md`.
