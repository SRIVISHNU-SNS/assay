<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/brand/assay-fullmark-reverse.svg">
    <img src="../assets/brand/assay-fullmark.svg" alt="Assay" width="170">
  </picture>
</p>

# Running a gold audit

This guide walks through a complete audit with the command line, from a trace
table to a verified certificate. The short version is:

```
report -> plan -> design -> label -> ingest -> certify -> verify
```

The same workflow is available in one local browser page with `assay studio`;
section 8 covers Studio. If a cheap automatic judge screens accepted traces
before the human audit, add `--judge-labels judge.csv` to `report`, `plan`,
`design`, `certify`, and `verify`; section 3 covers the file format and what
changes.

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

If your table uses common aliases instead of the canonical names, add
`--auto-columns` to any command that reads the corpus, or pass
`auto_columns=True` to `load_traces` / `load_corpus`. Detection is
case-insensitive and fills only canonical columns that are absent using common
aliases:

| Canonical role | Example aliases |
|---|---|
| `trace_id` | `trace`, `id`, `row_id`, `example_id`, `sample_id` |
| `prompt_id` | `prompt`, `question_id`, `problem_id`, `pid`, `uuid` |
| `verdict` | `accepted`, `is_correct`, `correct`, `passed`, `pass`, `verifier_verdict`, `ok` |
| `group` | `source`, `dataset`, `category`, `domain`, `topic` |
| `problem` | `question`, `prompt_text`, `input`, `query` |
| `reference` | `answer`, `gold_answer`, `reference_answer`, `ground_truth`, `target` |
| `response` | `generation`, `output`, `completion`, `model_response`, `model_output` |

Each column is used for at most one role. With no flag, the loader still uses
the explicit canonical column names only. `detect_columns(columns)` returns
the guessed mapping in Python, and Studio shows the detected columns after
every corpus upload.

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
| `rater.html` | rater | Single-file offline rater app with the same blinded items. Open it in a browser; it saves progress locally and exports a completed `sheet.csv` for ingest. It contains only blind ids, prompts, references, and responses. |
| `responses/<blind_id>.txt` | rater | Full response text for each sampled item. |
| `RATER_INSTRUCTIONS.md` | rater | Label definitions and judging rules, including how to use `rater.html`. |
| `key.csv` | organizer only | Real `trace_id`, `blind_id`, `prompt_id`, optional `group`, `K`, `S`, `stratum`, plus `look` for a sequential design, and `is_seed` and `seed_gold` when seed items are planted. Never send this to raters. |
| `design.json` | organizer | Stage, corpus digest, seed, allocation, `n_sampled` audit items, `n_seeds`, a `seed_planting` summary when seeds are used, a `screening` summary when judge labels are used, `looks` and per-stratum `allocated_by_look` for a sequential design, and per-stratum weights, available traces, and allocated counts. |

`rater.html` is self-contained: it makes no network calls, needs no server, and
does not carry `key.csv`, `K`, `S`, strata, real trace ids, or look assignments.
Raters can label one item at a time with the mouse or keyboard (`1` correct,
`0` wrong, `U` uncertain, arrows or `J`/`K` to move), add confidence and notes,
and click "Download sheet.csv" when finished. Work autosaves in that browser's
`localStorage`, so the same file and browser restore progress until the rater
clears saved work. Studio packages `sheet.csv`, `rater.html`,
`RATER_INSTRUCTIONS.md`, and `responses/` into `rater_packet.zip` without the
private key.

Sampling is a simple random sample without replacement of accepted traces
within each stratum, independent across strata. `--allocation` picks how the
total `n` is split: `equal` (remainder to the largest strata),
`proportional` (remainder by largest fractional part, at least one per
stratum when `n` is at least the number of strata), or `sqrt`. Sample sizes
are capped at the number of traces available; if the requested total cannot
be placed, the design samples everything it can. Check the CLI output and
`n_sampled` vs `n_requested` in `design.json` before sending sheets out (a
judge filter or exclusions can leave fewer rows than requested).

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

### Screening with an automated judge

A judge is any automatic labeler, usually a cheap model prompt or a string
check, that labels every accepted trace `1` (looks correct), `0` (looks
wrong), or `UNCERTAIN`. Assay never treats that label as a gold label. It
uses the judge only to choose which accepted traces the human audit samples
from: traces labeled `1` are candidates for retention, and every other
accepted trace is flagged and dropped.

Make the judge labels once, before drawing the audit sample, and keep the
file. It is a table with `trace_id` and `judge_label` (or `label`) columns
and one row per accepted trace:

| `trace_id` | `judge_label` |
|---|---|
| `p0#0` | `1` |
| `p0#1` | `0` |
| `p12#1` | `UNCERTAIN` |

Labels are parsed like rater labels: `1`/`correct`/`true`/`yes` mean clean,
`0`/`wrong`/`false`/`no` mean flagged, and `UNCERTAIN` (or `?`) is flagged
and counted separately. Rows for traces the verifier rejected may be
included and are ignored. A missing accepted trace, a trace id not in the
corpus, a repeated id, or a blank or unknown label stops the command with an
error; nothing is dropped silently.

```
# Same workflow as above, with judge labels added.
assay report corpus.parquet --judge-labels judge.csv --budget 0.05 --delta 0.10
assay plan corpus.parquet --judge-labels judge.csv --budget 0.05 --sizes 200,400
assay design corpus.parquet --n 400 --allocation proportional --seed 2026 \
    --judge-labels judge.csv --out audit/main
# ... label and ingest audit/main as usual ...
assay certify corpus.parquet --labels audit/main/labels.csv \
    --judge-labels judge.csv --budget 0.05 --delta 0.10 --out results/oneshot
assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv --judge-labels judge.csv \
    --keep results/oneshot/keep.csv
```

How the files change:

- The design samples a simple random sample without replacement from the
  judge-clean accepted traces of each stratum, so `sheet.csv` and `key.csv`
  look the same as without a judge and contain only clean traces. The
  allocation weights are the judge-clean counts `C_s`, recorded as `weight`
  in `design.json` alongside `n_accepted` and `n_flagged` for every stratum.
  `design.json` also records the `screening` summary (`labels_digest`,
  `n_accepted`, `n_clean`, `n_flagged`, `n_uncertain`, `keep_rule`).
- `ingest` does not change. The resolved labels only cover the clean traces
  that were sampled. `certify` rejects a labels file that contains a trace
  the judge flagged, because that trace was never in the audited pool.
- A screened certificate has an extra `screening` block and binds the judge
  labels by digest. Its bound, retained set, and `n_retained` refer to the
  retained judge-clean traces, while `fraction_retained` still divides by
  all accepted traces in the corpus. `keep.csv` still has one row per
  accepted trace; flagged accepted traces are present with `keep = 0`.
- `verify` requires `--judge-labels` for a screened certificate and fails if
  the file's digest differs. Passing `--judge-labels` for an unscreened
  certificate is also an error, so old certificates verify exactly as
  before, without the flag.
- Two-stage audits work the same way: add `--judge-labels` to `design
  --for-cert` and to the pilot and certification `certify` calls. Both
  samples are drawn from the judge-clean traces, and the pilot traces are
  excluded from the certification sample as usual.
- In Python, `design_audit`, `run_oneshot`, `run_twostage`,
  `verify_certificate`, `build_report`, and `plan_audit` accept
  `judge_labels=` as a table or as a precomputed `JudgeScreen` from
  `screen_corpus(corpus, table)`. Reusing the screen skips re-validating the
  table; a screen computed for a different corpus is rejected.

No assumption is made about the judge's accuracy. A judge that catches wrong
traces makes the clean pool cleaner and lets a fixed label budget retain
more; a judge that flags many correct traces shrinks the pool and the kept
share; a judge that misses errors leaves them in the pool for the human
sample to find, and a judge that flags correct traces more readily than wrong
ones can leave a clean pool that is dirtier than the accepted corpus. The
guarantee still covers that clean pool; what the judge controls is how much
can be kept, not whether the bound is valid. Two failure modes void a
screened guarantee: changing the judge, its prompt, or its threshold after
looking at human labels and reusing the same audit, and labeling flagged
traces by hand and mixing them into the clean sample. Decide the judge and
freeze its labels before `design`, and let `verify` check the digest.

### Pre-registering sequential looks

A sequential audit fixes the number of looks before any labels are seen:

```
assay design corpus.parquet --n 600 --allocation proportional --seed 2029 \
    --looks 3 --out audit/sequential
```

`--looks K` draws the usual stratified sample, then randomly orders the sampled
traces within each stratum and splits them into `K` batches as evenly as
possible. `key.csv` gains a `look` column with values `1` through `K` for real
audit items; seed items, if any, have a blank look and stay outside the resolved
labels as usual. `design.json` records `looks` and `allocated_by_look` for each
stratum. Neither `sheet.csv` nor `rater.html` changes: raters never see the
look assignment. Because the batches are cut from a random order, the items
with `look <= k` are a simple random sample without replacement within each
stratum for every `k`.

After ingest, `labels.csv` carries the look assignment from the private key.
Certify with:

```
assay certify corpus.parquet --labels audit/sequential/labels.csv \
    --method sequential --rule threshold --budget 0.05 --delta 0.10 \
    --out results/sequential
```

`--looks` on `certify` is optional; without it, the largest look in the labels
is used. Each look spends `delta / K` of the confidence budget and computes the
same simultaneous exact bounds over strata within that look (Bonferroni or
Sidak). A union bound over all `K` looks and the strata gives simultaneous
coverage of every look's bounds with probability at least `1 - delta`. The
procedure checks looks in order and stops at the first look whose chosen set
meets the budget. If no look certifies, nothing is retained. The certificate
records the stopping look and a history table; labels in later looks are not
used once it stops. Judge screening works the same way: add `--judge-labels`
to `design` and `certify`, and the guarantee covers the retained judge-clean
pool.

Recheck labels can also be passed to `--method sequential`; see "Rechecking
audit labels" below. The pre-registration is part of the guarantee. Do not add
looks after looking at labels, change the look assignments, or choose a later
look's result over an earlier certifying one. `verify` checks both the labels digest and the look
digest, so a changed assignment fails verification even when every label value
is unchanged.

## 4. Collect labels

For a certificate that will be used in a paper or a public claim, use two
independent raters and adjudicate the disagreements. Give each rater only
`rater.html` (or `sheet.csv` and `responses/`) and `RATER_INSTRUCTIONS.md`. A
few rules that matter for the statistics:

- Every sampled item needs a label. A rater may write `UNCERTAIN`, but it
  should be rare; persistent uncertainty is what adjudication is for.
- Do not drop items because they are hard, ambiguous, or long. Dropping
  items based on their content breaks the probability sample.
- Do not judge with knowledge of the verifier's verdict or of the other
  rater's label. Guessing what the verifier said biases the audit toward
  agreement with it.
- Keep the returned sheets unchanged. `assay ingest` reads them as CSV. If a
  rater uses `rater.html`, the exported `sheet.csv` has the layout ingest
  expects; do not edit its blind ids or row order.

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

Add `--judge-labels judge.csv` to certify a judge-screened audit. For a
screened audit the procedure treats the judge-clean count `C_s` as the
stratum weight; the arithmetic and the options are otherwise the same, and
the certificate gains a `screening` block.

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

For a judge-screened two-stage audit, add `--judge-labels judge.csv` to each
of the three commands. Both the pilot and certification samples are drawn
from judge-clean traces, and the certificate's `screening` block covers both
stages.

`--for-cert` recomputes the pilot rule from `--pilot-labels` and `--budget`
so both sides use the same rule family and budget; it refuses to draw a
design if the pilot kept nothing. The certification design samples from the
traces left after removing every pilot trace, and records the pilot labels
digest, the pilot rule, and the pilot's retained strata in `design.json`.
The two-stage certificate uses the pilot counts as known and bounds the
unseen remainder of each retained stratum at level `delta / |G*|`. The
`plugin` output from step 6a is not a certificate; it is the pilot rule.

### Rechecking audit labels

The one-shot and sequential certified methods assume the resolved audit labels
are gold. To bound how many of them could be wrong, draw a fresh blinded
recheck sample from the audited traces and have a rater relabel it
independently:

```
assay recheck --design audit/main --labels audit/main/labels.csv \
    --n 100 --allocation proportional --seed 2030 --out audit/recheck
#    Send audit/recheck/sheet.csv (or rater.html), responses/, and
#    RATER_INSTRUCTIONS.md to a rater. Keep audit/recheck/key.csv private.
assay ingest --key audit/recheck/key.csv --rater-a audit/recheck/rater_a.csv \
    --uncertain-as wrong --out audit/recheck/labels.csv

assay certify corpus.parquet --labels audit/main/labels.csv \
    --recheck-labels audit/recheck/labels.csv --recheck-share 0.5 \
    --method certified --rule threshold --budget 0.05 --delta 0.10 \
    --out results/oneshot

assay verify results/oneshot/certificate.json corpus.parquet \
    --labels audit/main/labels.csv \
    --recheck-labels audit/recheck/labels.csv --keep results/oneshot/keep.csv
```

`assay recheck` samples audited traces by SRSWOR within each stratum, using the
same allocation options as `design`, and writes the usual blinded packet
(`sheet.csv`, `rater.html`, `responses/`, `RATER_INSTRUCTIONS.md`, and the
private `key.csv`). `--n` is capped at the number of resolved audited labels in
each stratum; if the total cannot be placed, `design.json` and the command
output report the shortfall and warn. Resolve the returned recheck sheet with
`assay ingest` exactly like the audit sheet. The recheck labels file has the
same `trace_id`, `gold`, and `source` columns.

At certification time each rechecked stratum gets an exact hypergeometric upper
bound `u_s` on the number of mislabeled audit labels from the observed
disagreement count, the adjusted wrong count `x'_s = min(n_s, x_s + u_s)`, and
an audit bound computed from `x'_s`. `--recheck-share` (default `0.5`) splits
`delta`: `share * delta` is spent on the label-error bounds and
`(1 - share) * delta` on the audit-sampling bounds, with a simultaneous
calibration and union bound over both sides and strata. Rechecking all audited
labels makes `u_s` the exact disagreement count. A stratum with audit labels
but no recheck labels gets `u_s = n_s`, adjusted wrong count `n_s`, and upper
bound `1.0`, plus a warning; rechecking at least one label in every audited
stratum avoids that.

Recheck is supported for `--method certified` (one-shot) and
`--method sequential`. Two-stage and plugin runs reject `--recheck-labels`.

For a sequential audit, use the same blinded recheck design. The recheck sheet
and key carry no look column; at certification time each recheck trace maps
back to its original audit label and that label's pre-registered look. At look
`k`, the cumulative recheck labels whose original audit labels have
`look <= k` bound mislabeled labels among the cumulative audit labels with
`look <= k`, and the audit bound uses the resulting cumulative adjusted wrong
counts. Each look splits `delta / K` into an audit side and a recheck side
according to `--recheck-share`, calibrated simultaneously over strata, and the
union bound covers both sides, all strata, and all looks. Pass `--looks` and
`--recheck-labels` (and optionally `--recheck-share`) to `assay certify`. The
top-level `recheck` counts describe the whole recheck file, while
`recheck.strata`, the strata rows, and the `sequential.history` rows report
cumulative counts through the stopping look. Recheck labels whose original
audit labels have a later look than the stopping look are unused and produce a
warning; at an early look a stratum with no cumulative recheck labels yet gets
bound `1.0` and a warning, and can receive a finite bound at a later look.

Recheck composes with judge screening: pass `--judge-labels` to design,
certify, and verify as usual, and draw the recheck from the judge-clean audit
labels (the recheck design reads the original key, so pass the original design
directory). The guarantee then rests on three assumptions: the recheck labels
are correct gold labels, the audit labels were collected on a probability
sample of each stratum, and the recheck sample was drawn independently of the
audit labels. Hand-picking items to recheck, showing the rater the original
labels, or drawing the recheck from a biased subset voids the bound. The
certificate gains a `recheck` block, and its proof pack embeds
`recheck_labels.csv`.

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

For a two-stage certificate add `--pilot-labels pilot/pilot_labels.csv`; for
a judge-screened certificate add `--judge-labels judge.csv`; for a rechecked
one-shot or sequential certificate add `--recheck-labels
audit/recheck/labels.csv`. `verify`
requires the recheck labels for a certificate with a `recheck` block, rejects
recheck labels for a certificate without one or for an unsupported method, and
exits non-zero if anything does not match. For a rechecked certificate the
proof pack already includes `recheck_labels.csv`, so
`assay verify results/oneshot/proof.assay` works offline. See
`docs/certificate-format.md` for the fields and what is checked.

To build a training set, join `keep.csv` on `trace_id` and keep the rows with
`keep == 1`. `keep.csv` lists every accepted trace of the corpus with a 0 or
1, not only the retained ones. In a screened certificate, judge-flagged
accepted traces appear in `keep.csv` with `keep = 0`; they are never kept,
and the certificate says nothing about their wrong rate.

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
  informative as the seeds resemble the audit items. A one-shot or sequential
  recheck bounds how many audit labels could be wrong, but only if the recheck
  sample is a fresh independent probability sample within each audited stratum
  and the recheck labels are themselves gold. Hand-picking suspicious items or
  revealing the original labels to the recheck rater voids the bound.
- **Changing the corpus.** Adding, removing, re-filtering, or re-scoring
  traces changes the pool the certificate is about. Certify the corpus you
  will train on.
- **Changing the weighting.** The certificate covers each accepted trace
  once. Prompt-balanced or token-weighted training is a different quantity.
- **Reusing the same labels for selection and certification outside the
  two-stage method.** Both certified methods account for their own
  selection; ad hoc looks at the labels followed by a different rule do not.
- **Changing or reusing the judge screen in a screened audit.** Judge labels
  must be complete and fixed before the audit sample is drawn. Tuning the
  judge or its threshold after seeing human labels and then reusing the same
  audit breaks the fixed-pool premise. The certificate covers only the
  retained judge-clean traces; its validity does not assume the judge is
  accurate, but changing the judge invalidates the binding digest.
- **Mixing flagged traces back in.** In a screened audit the human sample
  contains only judge-clean traces. Labeling flagged traces and adding them
  to the retained set is outside the certificate. `keep.csv` marks every
  flagged accepted trace with `keep = 0`.

The full statement of assumptions and proofs is in `docs/methods.md`.
