<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/brand/assay-fullmark-reverse.svg">
    <img src="../assets/brand/assay-fullmark.svg" alt="Assay" width="170">
  </picture>
</p>

# Certificate format

`assay certify` writes three files into its output directory:

- `certificate.json`: the machine readable record described here;
- `certificate.md`: a human summary of the same record;
- `keep.csv`: one row per accepted trace with a `keep` column of `0` or `1`,
  written only when the result retains a non-empty selection.

`certificate.json` uses the schema tag `assay.certificate/v1`. The schema and
the method identifiers are expected to stay stable within 0.1.x; anything
that changes them will be listed in `CHANGELOG.md`.

## Top-level fields

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Always `assay.certificate/v1`. |
| `assay_version` | string | Version of Assay that produced the record. |
| `created_at` | string | UTC timestamp. Not checked by `assay verify`. |
| `method` | string | `oneshot_cp`, `twostage_cp`, `sequential_cp`, or `plugin`. See below. |
| `certified` | bool or null | `true` or `false` for the certified methods; `null` for `plugin`. |
| `corpus` | object | Digest and counts of the audited corpus. |
| `parameters` | object | `budget`, `delta`, `rule`, `simultaneous`, sequential fields for `sequential_cp`, and `recheck_share` when recheck labels were used. |
| `audit` | object | Digest and count of the labels file; `sequential_cp` also records `look_digest`. |
| `screening` | object (optional) | Judge screening summary. Present only when judge labels were supplied; absent on unscreened certificates. |
| `recheck` | object (optional) | Label-error recheck summary. Present only on `oneshot_cp` or `sequential_cp` certificates produced with recheck labels; absent otherwise. |
| `strata` | list | One entry per stratum. For `sequential_cp` the bounds and counts are cumulative through the final reported look. |
| `sequential` | object (optional) | Sequential look history. Present only on `sequential_cp` certificates. |
| `pilot` | object or null | Pilot audit details for `twostage_cp`, otherwise `null`. |
| `decision` | object | The retained set, the rule that chose it, and the risk numbers. |
| `guarantee` | object or null | The one-sided guarantee when the result is certified; otherwise `null`. |
| `warnings` | list of strings | Notes such as unaudited strata or a failed certification. Not checked by `assay verify`. |

### Method identifiers

`oneshot_cp`, `twostage_cp`, and `sequential_cp` are identifiers, not
descriptions of the arithmetic. The certified methods all use the exact
hypergeometric bound `hypergeom_upper`; the `_cp` suffix was kept so that the
schema does not change meaning between releases. `plugin` is point-estimate selection with
no bound, no confidence level, and no guarantee; `certified` is `null` and
`guarantee` is `null` in every `plugin` record.

### `corpus`

| Field | Meaning |
|---|---|
| `digest` | `sha256:` digest over `trace_id`, `prompt_id`, verdict, and group of every trace, sorted by `trace_id`. Text columns are not covered. |
| `n_prompts`, `n_traces`, `n_accepted` | Corpus counts. |
| `strata_by` | `["K", "S"]`, or `["group", "K", "S"]` when a group column is in use. |

### `parameters`

| Field | Meaning |
|---|---|
| `budget` | Largest acceptable wrong share of the retained pool, in `(0, 1)`. |
| `delta` | Allowed probability that the guarantee fails, in `(0, 1)`. Confidence is `1 - delta`. |
| `rule` | `threshold` (candidates `S >= s0`) or `ranked` (prefixes of strata sorted by bound or estimate). |
| `simultaneous` | `bonferroni` or `sidak` for `oneshot_cp` and `sequential_cp`; `bonferroni_over_retained_strata` for `twostage_cp`; `null` for `plugin`. |
| `looks` | Number of pre-registered looks `K`, for `sequential_cp` only. |
| `alpha_spending` | Always `"equal"` for `sequential_cp`; each look spends `delta / looks`. |
| `recheck_share` | Share of `delta` spent on label-error bounds, in `(0, 1)`. Present only when recheck labels were used (default `0.5`). For `sequential_cp`, `share * (delta / looks)` is spent per look on the recheck side and `(1 - share) * (delta / looks)` per look on the audit side. |

### `audit`

`labels_digest` is the SHA-256 over `trace_id<TAB>gold<LF>` lines sorted by
`trace_id`, and `n_labels` is the number of labels.

For `twostage_cp`, `audit` refers to the certification labels. The pilot
labels are recorded in `pilot.labels_digest`. For `sequential_cp`, `audit`
covers the whole labels file, including labels for looks after an early stop;
`look_digest` is the digest over `trace_id<TAB>look<LF>` sorted by `trace_id`.
The counts in `strata` and `decision` are cumulative through the final
reported look, not all labels in the file. When recheck labels were used,
their digest and counts are recorded in `recheck.labels_digest` and
`recheck.n_labels`; `audit` still covers the original audit labels.

### `screening`

Present only when judge labels were supplied, and placed between `audit` and
`strata`. Unscreened certificates omit the key entirely.

| Field | Meaning |
|---|---|
| `labels_digest` | SHA-256 over `trace_id<TAB>code<LF>` lines for every accepted trace, sorted by `trace_id`, where `code` is `1` (judge-clean), `0` (flagged), or `uncertain` (flagged as uncertain). The canonical codes do not depend on row order or label spelling in the input table. |
| `n_accepted` | Accepted traces in the corpus. |
| `n_clean` | Accepted traces the judge labeled `1`; this is the audited pool. |
| `n_flagged` | Accepted traces not labeled `1` (`n_accepted - n_clean`). |
| `n_uncertain` | Of the flagged traces, how many carried an `UNCERTAIN` label. |
| `keep_rule` | Always `"judge_label = 1"`. |

The judge labels file is a table with `trace_id` and `judge_label` (or
`label`) columns. Every accepted trace must appear exactly once with a
valid label; rows for verifier-rejected traces are allowed and ignored.
Labels parse like rater labels: `1`/`correct`/`true`/`yes` mark a trace clean,
`0`/`wrong`/`false`/`no` flag it, and `UNCERTAIN` (or `?`) flags it and
increments `n_uncertain`. The judge labels are fixed before the audit sample
is drawn; the certificate's guarantee does not assume the judge is accurate.

### `recheck`

Present only on a `oneshot_cp` or `sequential_cp` certificate produced with
recheck labels. It records the independent recheck sample and how it widened
the bounds for audit label errors. The recheck labels are a fresh
within-stratum SRSWOR sample of the original audit labels, drawn and resolved
with the same blinded tools as the audit.

| Field | Meaning |
|---|---|
| `labels_digest` | SHA-256 over `trace_id<TAB>gold<LF>` lines of the resolved recheck labels, sorted by `trace_id`. |
| `n_labels` | Number of recheck labels in the whole file. For `sequential_cp` this includes recheck labels matched to audit labels from looks after an early stop. |
| `n_mismatches` | Rechecked labels in the whole file that disagree with the original audit label for the same trace. |
| `alpha_share` | The `recheck_share` parameter: share of `delta` assigned to label-error bounds. |
| `delta_audit` | `(1 - alpha_share) * delta`, the total risk budget for audit-sampling bounds. For `sequential_cp` this is split equally across looks. |
| `delta_recheck` | `alpha_share * delta`, the total risk budget for label-error bounds. For `sequential_cp` this is split equally across looks. |
| `strata` | One entry per audited stratum, in corpus order, for the final reported look. |

Each `recheck.strata` entry has `key`, `stratum`, `n_audited`, `n_rechecked`,
`n_mismatches`, `max_mislabels` (`u_s`, the exact upper bound on mislabeled
audit labels in the stratum), `n_wrong_before` (`x_s`), `n_wrong_adjusted`
(`x'_s = min(n_s, x_s + u_s)`), `alpha_audit`, `alpha_recheck`,
`upper_bound_before` (the bound without the adjustment), and `upper_bound_after`
(the bound that entered the rule selection). Strata with no recheck labels
have `max_mislabels = n_audited`, `n_wrong_adjusted = n_audited`, and
`upper_bound_after = 1.0`.

For `sequential_cp`, the top-level `recheck.n_labels` and
`recheck.n_mismatches` cover the whole recheck file, while `recheck.strata`,
the `strata` rows, and the final `sequential.history` entry report cumulative
recheck counts and bounds at the final reported look. A recheck trace is
matched to its original audit label and that label's look; labels whose
original audit labels have a later look than an early stop are unused. At look
`k`, `n_audited`, `n_rechecked`, and `n_mismatches` are cumulative over labels
with look at most `k`, and `alpha_audit` and `alpha_recheck` are the per-look,
per-stratum levels (each side calibrated simultaneously over strata at
`delta / looks` times its share). `upper_bound_before` and
`upper_bound_after` are the audit bounds from the cumulative audit counts
before and after the cumulative label-error adjustment.

### `sequential`

Present only on `sequential_cp` certificates. It records the pre-registered
looks and the history of looks that were evaluated.

| Field | Meaning |
|---|---|
| `n_looks` | Pre-registered number of looks `K`. |
| `alpha_per_look` | `delta / K`, the total risk budget per look. |
| `stopping_look` | The first look whose chosen set met the budget, or `null` when no look certified. |
| `history` | One entry per evaluated look, in order, ending at `stopping_look` or at look `K`. |

Each history entry has `look`, `new_labels` (labels whose `look` equals this
look), `n_labels` and `n_wrong` (cumulative through this look), `decision`
(the decision block at this look; `keep_digest` is set only when the look
certified), `certified` (whether this look is the stopping look), and
`stopped` (same boolean). When recheck labels were used, each history entry
also has `n_rechecked` and `n_mismatches` (cumulative at this look) and
`recheck_strata`, the per-stratum `recheck.strata`-shaped list for this look.
The top-level `decision` and `strata` describe the final history entry; labels
in looks after `stopping_look` are not evaluated and produce a warning.

### `strata`

Every stratum of the accepted corpus appears, including strata with no
labels. Common fields on each entry:

| Field | Meaning |
|---|---|
| `key` | `{"K": ..., "S": ...}`, plus `"group"` when present. |
| `stratum` | Display label such as `K=2,S=1`. |
| `weight` | Accepted traces in the stratum, `W_s`; in a screened certificate, judge-clean accepted traces, `C_s`. |
| `n_prompts` | Prompts with accepted traces in the stratum. |
| `n_audited` | Labels that entered the bound; `0` if unaudited. |
| `n_wrong` | Audited traces labelled wrong. |
| `wrong_rate` | `n_wrong / n_audited`, or `null` without labels. |

In a screened certificate each stratum entry also carries `n_accepted` (all
accepted traces in the stratum) and `n_flagged` (`n_accepted - weight`).
The same two fields appear on the pilot-stratum entries in `pilot.strata` for
`twostage_cp`.

For `oneshot_cp` and `sequential_cp`, each entry also has `upper_bound` (the
exact one-sided bound `U_s`, `1.0` when unaudited) and `alpha` (the audit
level spent on that stratum). When recheck labels were used, these are the
adjusted bound `U'_s` and `alpha_audit`, and each entry adds `n_rechecked`,
`n_mismatches`, `max_mislabels`, `n_wrong_adjusted`, `alpha_recheck`, and
`upper_bound_before`; `n_wrong` remains the original observed wrong count.
The same values are summarized in `recheck.strata`. For `sequential_cp`
these fields are cumulative through the final reported look, and
`n_audited`, `n_wrong`, and the recheck counts cover only labels with look at
or before that look.

For `twostage_cp`, each entry also has `in_pilot_rule` (whether the pilot
retained the stratum), `pilot_n_audited`, `pilot_n_wrong`, `estimate`, and,
for strata in the pilot rule, `upper_bound` and `alpha`. The certification
counts are in `n_audited` and `n_wrong`. `upper_bound` for a stratum outside
the pilot rule is present but is not part of the bound; `certificate.md`
shows it as `n/a`.

`plugin` entries carry only the common fields (plus `n_accepted` and
`n_flagged` when judge-screened).

### `pilot`

`pilot` is `null` except for `twostage_cp`, where it contains
`labels_digest`, `n_labels`, `n_pilot_wrong`, `rule` (the rule the pilot
selected), `estimated_risk` (the pilot's weighted estimate for the proposed
set), and `strata` (pilot `n_audited`, `n_wrong`, `wrong_rate`, and the
Jeffreys `estimate` for each stratum).

### `decision`

| Field | Meaning |
|---|---|
| `rule` | `{"type": "threshold", "min_s": s0}` or `{"type": "ranked", "order": [...]}` (the stratum order, cleanest first); `null` if no candidate was feasible. |
| `retained_strata` | Keys of the retained strata. |
| `retained_names` | Display labels of the retained strata. |
| `n_retained` | Accepted traces in the retained strata; in a screened certificate, judge-clean traces retained. |
| `fraction_retained` | Share of accepted traces retained; in a screened certificate the denominator is still all accepted traces in the corpus (`corpus.n_accepted`), not the judge-clean count. |
| `estimated_risk` | Weighted wrong-rate estimate of the retained pool: Jeffreys-smoothed stratum estimates with unaudited strata counted as wholly wrong. Descriptive only; not used in the bound. |
| `risk_upper_bound` | The bound `B(G)`, or `null` if no candidate was feasible or the method is `plugin`. |
| `keep_digest` | SHA-256 over the retained real trace ids, sorted, one per line. `null` when nothing is retained. |

For `twostage_cp`, `decision.retained_strata` is the pilot's proposed set.
It is populated even when certification fails, because the proposed set is
what was tested; `guarantee` is `null` and `keep.csv` is absent in that case.
`certified` tells the two apart.

In a screened certificate `keep.csv` still has one row per accepted trace:
judge-clean traces in retained strata have `keep = 1`, and every flagged
accepted trace is present with `keep = 0`. `keep_digest` covers the sorted
ids of the `keep = 1` rows. `decision.estimated_risk` is the weighted estimate
over the retained judge-clean strata.

### `guarantee`

Present only when `certified` is `true`. It contains `confidence` (`1 -
delta`), `budget`, `risk_bound`, `scope`, and a plain-language `statement`.
The scope names what the guarantee conditions on: the corpus and the audit
labels for `oneshot_cp`; additionally the pilot audit for `twostage_cp`; the
sequential audit labels and, when stopped, the stopping look for
`sequential_cp`; for a screened certificate it also names the judge labels
and the retained judge-clean pool; for a rechecked certificate it also names
the recheck labels. The statement then records the judge labels digest, says
the judge labels were fixed before the audit sample was drawn, and states
that no assumption is made about the judge's accuracy. When recheck labels
were used, the statement records the cumulative number of rechecked labels
and disagreements at the reported look (for sequential), the split of `delta`
between audit-sampling and label-error bounds, and the three assumptions: the
recheck labels are correct gold labels, the audit labels came from a
probability sample of each stratum (nested across looks for sequential), and
the recheck sample was drawn independently of the audit labels. It is a
guarantee about the realized retained (judge-clean) pool given the corpus
and the labels, not about future corpora, flagged traces, or model quality.

When certification fails, `guarantee` is `null`, `decision.risk_upper_bound`
holds the computed bound that exceeded the budget (if a candidate was
feasible), `keep_digest` is `null`, and no `keep.csv` is written. A stale
`keep.csv` from an earlier run in the same directory is deleted.

## Verifying a certificate

`assay verify certificate.json corpus --labels labels.csv [--pilot-labels
pilot.csv] [--judge-labels judge.csv] [--recheck-labels recheck.csv] [--keep
keep.csv]` recomputes the certificate from the corpus and the labels and
compares:

- whether the certificate has a `screening` block matches whether
  `--judge-labels` was supplied. A screened certificate cannot be verified
  without the judge labels, and judge labels given for an unscreened
  certificate are an error rather than being ignored;
- whether the certificate has a `recheck` block matches whether
  `--recheck-labels` was supplied. A rechecked certificate cannot be verified
  without the recheck labels, recheck labels given for a certificate without
  a `recheck` block are an error, and a certificate whose method is not
  `oneshot_cp` or `sequential_cp` cannot carry a `recheck` block;
- the judge labels digest against the `screening.labels_digest` before
  recomputing, so a changed judge labels file is reported as
  `judge_labels: the judge labels file does not match the digest in the
  certificate`;
- the labels digest (and the pilot labels digest for `twostage_cp`, and the
  recheck labels digest for a rechecked certificate) first, so a wrong labels
  file is reported as such;
- `method`, `certified`, `corpus`, `parameters`, `audit`, `screening` (for
  screened certificates), `recheck` (for rechecked certificates), `strata`,
  `sequential` (for `sequential_cp`), `pilot`, `decision`, and `guarantee`,
  field by field, with numbers compared to `1e-9`;
- the absence of unexpected fields outside those blocks and `created_at`,
  `warnings`, and `assay_version`;
- `keep.csv`, row by row, when one is supplied: its trace ids must be
  exactly the accepted traces of the corpus, and each `keep` value must
  match the retained set.

`created_at`, `warnings`, and `assay_version` are not required to match. If
`assay_version` differs from the installed version, verification notes it
and continues; a mismatch in any checked field is a problem. For `plugin`,
verification notes that no guarantee is claimed. For a valid screened
certificate, verification adds a note that the guarantee covers the retained
judge-clean pool. For a valid sequential certificate, verification notes the stopping look. For
a valid rechecked certificate, verification adds a note with the number of
mismatches among the rechecked labels and states that the recheck labels are
assumed correct. It exits non-zero when any check fails.

Verification shows that the certificate is internally consistent with the
given corpus, labels, and (for a screened certificate) judge labels, and
recheck labels where present. It cannot check that the labels are right,
that the sample was drawn as the design says, that sequential looks were
pre-registered before labels were seen, or that the judge labels were fixed
before the sample was drawn; the look digest and judge digest bind which
assignments and labels were used, not when they were produced. Likewise it
cannot check that the recheck sample was drawn independently or that the
recheck labels are gold, and it cannot detect unused recheck labels matched
to later looks. Those assumptions are stated in `docs/methods.md`.

## Proof packs

`assay certify` also writes `proof.assay`, a zip archive with schema
`assay.proof/v1` and a `manifest.json` listing every member's size and
SHA-256. Members are `certificate.json`, `certificate.md`, `corpus.parquet`
(minimal canonical corpus), `labels.csv`, and, when applicable,
`pilot_labels.csv`, `judge_labels.csv`, `recheck_labels.csv`, and `keep.csv`.
`assay verify proof.assay` checks the manifest hashes and then runs the same
checks as `verify_certificate` using the embedded files. A proof pack for a
rechecked certificate must contain `recheck_labels.csv`; a pack with
`recheck_labels.csv` for a certificate without a `recheck` block is rejected,
as is a rechecked certificate missing the embedded file. The manifest detects
edited or swapped members but does not strengthen the statistical assumptions
above.
