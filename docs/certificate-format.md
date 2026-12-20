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
| `method` | string | `oneshot_cp`, `twostage_cp`, or `plugin`. See below. |
| `certified` | bool or null | `true` or `false` for the certified methods; `null` for `plugin`. |
| `corpus` | object | Digest and counts of the audited corpus. |
| `parameters` | object | `budget`, `delta`, `rule`, `simultaneous`. |
| `audit` | object | Digest and count of the labels used in the bound. |
| `strata` | list | One entry per stratum. |
| `pilot` | object or null | Pilot audit details for `twostage_cp`, otherwise `null`. |
| `decision` | object | The retained set, the rule that chose it, and the risk numbers. |
| `guarantee` | object or null | The one-sided guarantee when the result is certified; otherwise `null`. |
| `warnings` | list of strings | Notes such as unaudited strata or a failed certification. Not checked by `assay verify`. |

### Method identifiers

`oneshot_cp` and `twostage_cp` are identifiers, not descriptions of the
arithmetic. Both methods use the exact hypergeometric bound
`hypergeom_upper`; the `_cp` suffix was kept so that the schema does not
change meaning between releases. `plugin` is point-estimate selection with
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
| `simultaneous` | `bonferroni` or `sidak` for `oneshot_cp`; `bonferroni_over_retained_strata` for `twostage_cp`; `null` for `plugin`. |

### `audit`

`labels_digest` is the SHA-256 over `trace_id<TAB>gold<LF>` lines sorted by
`trace_id`, and `n_labels` is the number of labels.

For `twostage_cp`, `audit` refers to the certification labels. The pilot
labels are recorded in `pilot.labels_digest`.

### `strata`

Every stratum of the accepted corpus appears, including strata with no
labels. Common fields on each entry:

| Field | Meaning |
|---|---|
| `key` | `{"K": ..., "S": ...}`, plus `"group"` when present. |
| `stratum` | Display label such as `K=2,S=1`. |
| `weight` | Accepted traces in the stratum, `W_s`. |
| `n_prompts` | Prompts with accepted traces in the stratum. |
| `n_audited` | Labels that entered the bound; `0` if unaudited. |
| `n_wrong` | Audited traces labelled wrong. |
| `wrong_rate` | `n_wrong / n_audited`, or `null` without labels. |

For `oneshot_cp`, each entry also has `upper_bound` (the exact one-sided
bound `U_s`, `1.0` when unaudited) and `alpha` (the level spent on that
stratum).

For `twostage_cp`, each entry also has `in_pilot_rule` (whether the pilot
retained the stratum), `pilot_n_audited`, `pilot_n_wrong`, `estimate`, and,
for strata in the pilot rule, `upper_bound` and `alpha`. The certification
counts are in `n_audited` and `n_wrong`. `upper_bound` for a stratum outside
the pilot rule is present but is not part of the bound; `certificate.md`
shows it as `n/a`.

`plugin` entries carry only the common fields.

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
| `n_retained` | Accepted traces in the retained strata. |
| `fraction_retained` | Share of accepted traces retained. |
| `estimated_risk` | Weighted wrong-rate estimate of the retained pool: Jeffreys-smoothed stratum estimates with unaudited strata counted as wholly wrong. Descriptive only; not used in the bound. |
| `risk_upper_bound` | The bound `B(G)`, or `null` if no candidate was feasible or the method is `plugin`. |
| `keep_digest` | SHA-256 over the retained real trace ids, sorted, one per line. `null` when nothing is retained. |

For `twostage_cp`, `decision.retained_strata` is the pilot's proposed set.
It is populated even when certification fails, because the proposed set is
what was tested; `guarantee` is `null` and `keep.csv` is absent in that case.
`certified` tells the two apart.

### `guarantee`

Present only when `certified` is `true`. It contains `confidence` (`1 -
delta`), `budget`, `risk_bound`, `scope`, and a plain-language `statement`.
The scope names what the guarantee conditions on: the corpus and the audit
labels for `oneshot_cp`, and additionally the pilot audit for
`twostage_cp`. It is a guarantee about the realized retained pool given the
corpus and the labels, not about future corpora or model quality.

When certification fails, `guarantee` is `null`, `decision.risk_upper_bound`
holds the computed bound that exceeded the budget (if a candidate was
feasible), `keep_digest` is `null`, and no `keep.csv` is written. A stale
`keep.csv` from an earlier run in the same directory is deleted.

## Verifying a certificate

`assay verify certificate.json corpus --labels labels.csv [--pilot-labels
pilot.csv] [--keep keep.csv]` recomputes the certificate from the corpus and
the labels and compares:

- the labels digest (and the pilot labels digest for `twostage_cp`) first,
  so a wrong labels file is reported as such;
- `method`, `certified`, `corpus`, `parameters`, `audit`, `strata`, `pilot`,
  `decision`, and `guarantee`, field by field, with numbers compared to
  `1e-9`;
- the absence of unexpected fields outside those blocks and `created_at`,
  `warnings`, and `assay_version`;
- `keep.csv`, row by row, when one is supplied: its trace ids must be
  exactly the accepted traces of the corpus, and each `keep` value must
  match the retained set.

`created_at`, `warnings`, and `assay_version` are not required to match. If
`assay_version` differs from the installed version, verification notes it
and continues; a mismatch in any checked field is a problem. For `plugin`,
verification notes that no guarantee is claimed. It exits non-zero when any
check fails.

Verification shows that the certificate is internally consistent with the
given corpus and labels. It cannot check that the labels are right or that
the sample was drawn as the design says; those assumptions are stated in
`docs/methods.md`.
