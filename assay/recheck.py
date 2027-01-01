"""Recheck designs and label-error adjustments for risk certificates.

The certified methods in :mod:`assay.certificate` assume that the audit labels
are gold.  If some audit labels are wrong, the bound computed from them can be
too optimistic.  A recheck buys protection against that failure mode without
relabelling the whole audit:

1. Draw a fresh blinded design from the *audited* traces, taking a simple
   random sample without replacement (SRSWOR) of ``m_s`` audited labels in
   each stratum ``s``.  The same offline rater tools and ``assay ingest``
   resolve the recheck labels.
2. Compare the recheck labels with the original audit labels.  In stratum
   ``s`` let ``d_s`` of the ``m_s`` rechecked labels disagree.  If the recheck
   labels are gold, the disagreements are the mislabeled audit labels in the
   recheck sample, so the number ``D_s`` of mislabeled audit labels among the
   ``n_s`` audited traces satisfies

       P(D_s <= u_s) >= 1 - alpha_recheck_s,
       u_s = round(hypergeom_upper(d_s, m_s, n_s, alpha_recheck_s) * n_s).

3. Replace the observed wrong count ``x_s`` by the worst-case adjusted count

       x'_s = min(n_s, x_s + u_s),

   which treats every potentially mislabeled audit label as a possibly hidden
   wrong trace.  Then compute the usual audit bound
   ``hypergeom_upper(x'_s, n_s, W_s, alpha_audit_s)``.

The total risk level ``delta`` is split between the audit-sampling side and
the label-error side, and a union bound over both sides and all strata keeps
the overall guarantee at ``1 - delta``.  For sequential audits, the recheck
design stays blinded and carries no look column; each recheck trace is matched
to its original audit label's look, and look ``k`` applies the same adjustment
to the cumulative counts using disagreements whose original labels have look
at most ``k``.  Each side is split across looks and combined with a union bound
over both sides, strata, and looks.  The bound is conditional on the recheck
sample being independent of the original labels and on the recheck labels
being correct; a biased or convenience recheck voids the guarantee just as a
biased audit sample does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from assay.audit import (
    AuditError,
    Design,
    _blind_codes,
    _is_blank,
    _key_seed_flags,
    allocate_capped,
    labels_digest,
    validate_labels_frame,
)
from assay.certify import AuditCounts
from assay.corpus import Corpus, StratumKey, stratum_dict, stratum_label
from assay.stats import hypergeom_upper, simultaneous_alphas


@dataclass
class RecheckBounds:
    """Per-stratum label-error adjustment for a certified audit.

    All arrays are indexed by stratum in the canonical corpus order.
    """

    upper: np.ndarray
    base_upper: np.ndarray
    audit_alpha: np.ndarray
    recheck_alpha: np.ndarray
    n_rechecked: np.ndarray
    n_mismatches: np.ndarray
    max_mislabels: np.ndarray
    x_adjusted: np.ndarray

    @property
    def total_rechecked(self) -> int:
        return int(self.n_rechecked.sum())

    @property
    def total_mismatches(self) -> int:
        return int(self.n_mismatches.sum())


@dataclass
class RecheckLookCounts:
    """Cumulative recheck evidence at each pre-registered sequential look.

    Row ``k`` of ``n_rechecked`` and ``n_mismatches`` counts recheck labels
    whose original audit label has look ``<= k + 1``. The totals cover the
    whole recheck labels table.
    """

    n_rechecked: np.ndarray
    n_mismatches: np.ndarray
    total_rechecked: int
    total_mismatches: int


def _stratum_key(row: dict, has_group: bool) -> StratumKey:
    group = None
    if has_group:
        value = row.get("group")
        group = None if _is_blank(value) or str(value).strip() == "" else str(value)
    try:
        k = int(row["K"])
        s = int(row["S"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AuditError("audit design key has a missing or invalid K/S column") from exc
    return (group, k, s)


def _key_order(key: StratumKey) -> tuple[str, int, int]:
    return ("" if key[0] is None else str(key[0]), int(key[1]), int(key[2]))


def _read_design_dir(audit_dir: str | Path) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    root = Path(audit_dir)
    if not root.is_dir():
        raise AuditError(f"audit design directory not found: {root}")
    key_path = root / "key.csv"
    sheet_path = root / "sheet.csv"
    if not key_path.exists():
        raise AuditError(f"audit design directory has no key.csv: {root}")
    if not sheet_path.exists():
        raise AuditError(f"audit design directory has no sheet.csv: {root}")
    key = pd.read_csv(key_path, dtype={"trace_id": str, "blind_id": str})
    sheet = pd.read_csv(sheet_path, dtype={"trace_id": str}, keep_default_na=False)
    required = {"trace_id", "blind_id", "K", "S"}
    missing = sorted(required - set(key.columns))
    if missing:
        raise AuditError(
            f"audit design key.csv is missing columns needed to draw a recheck: {missing}"
        )
    if "trace_id" not in sheet.columns:
        raise AuditError("audit design sheet.csv has no trace_id column")
    return root, key, sheet


def _response_text(root: Path, fields: dict) -> str:
    response_file = fields.get("response_file")
    if response_file is not None and str(response_file).strip() not in ("", "nan"):
        relative = str(response_file).strip()
        path = root / relative
        if not path.exists():
            path = root / "responses" / Path(relative).name
        if not path.exists():
            raise AuditError(
                f"response file {relative!r} referenced by the audit design is missing"
            )
        return path.read_text(encoding="utf-8")
    tail = fields.get("response_tail")
    return "" if _is_blank(tail) else str(tail)


def design_recheck(
    audit_dir: str | Path,
    labels: pd.DataFrame,
    n: int,
    *,
    allocation: str = "proportional",
    seed: int = 0,
    response_tail_chars: int = 3000,
) -> Design:
    """Draw a blinded recheck sample from the resolved audit labels.

    The returned design has the same layout as ``assay design``: a blinded
    sheet, a private key mapping the new blind ids back to the audited trace
    ids, response files, ``design.json``, rater instructions, and
    ``rater.html``.  Within each stratum the sample is a simple random sample
    without replacement of the audited labels that were resolved in
    ``labels``.  Stratum allocation is capped by the number of resolved labels
    in that stratum, so requesting more labels than exist samples all of them
    and records a warning in ``design.json``.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise AuditError("number of recheck labels must be a whole number")
    n = int(n)
    if n <= 0:
        raise AuditError("number of recheck labels must be positive")
    if response_tail_chars < 0:
        raise AuditError("response_tail_chars must be nonnegative")

    labels_df = validate_labels_frame(labels, "audit labels")
    root, key, sheet = _read_design_dir(audit_dir)
    source_meta: dict = {}
    meta_path = root / "design.json"
    if meta_path.exists():
        try:
            source_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            source_meta = {}

    key_ids = key["trace_id"].astype(str)
    if key_ids.duplicated().any():
        raise AuditError("audit design key.csv repeats trace ids")
    blind_ids = key["blind_id"].astype(str)
    if blind_ids.duplicated().any():
        raise AuditError("audit design key.csv repeats blind ids")
    seed_flags = _key_seed_flags(key)
    seed_ids = set(key_ids[seed_flags].tolist())
    real_mask = ~pd.Series(seed_flags, index=key.index, dtype=bool)
    real_key = key.loc[real_mask].copy()
    real_ids = set(real_key["trace_id"].astype(str).tolist())

    label_ids = set(labels_df["trace_id"].astype(str).tolist())
    seeded = sorted(label_ids & seed_ids)
    if seeded:
        raise AuditError(
            "labels include seeded check items that are not real audit traces: "
            f"{seeded[:5]!r}"
        )
    unknown = sorted(label_ids - real_ids)
    if unknown:
        raise AuditError(
            "labels refer to trace ids that are not real items in the audit design key: "
            f"{unknown[:5]!r}"
        )

    real_key["trace_id"] = real_key["trace_id"].astype(str)
    real_key["blind_id"] = real_key["blind_id"].astype(str)
    has_group = "group" in real_key.columns
    if has_group:
        real_key["group"] = [
            None if _is_blank(g) or str(g).strip() == "" else str(g)
            for g in real_key["group"].tolist()
        ]

    sheet_by_blind: dict[str, dict] = {}
    for row in sheet.to_dict(orient="records"):
        sheet_by_blind[str(row["trace_id"])] = row

    key_by_trace = {
        str(row["trace_id"]): row for row in real_key.to_dict(orient="records")
    }
    has_problem = "problem" in sheet.columns
    has_reference = "reference" in sheet.columns
    has_response = "response_file" in sheet.columns or "response_tail" in sheet.columns

    records: list[dict] = []
    for tid, _gold in zip(labels_df["trace_id"].astype(str), labels_df["gold"]):
        krow = key_by_trace[tid]
        blind = str(krow["blind_id"])
        srow = sheet_by_blind.get(blind)
        if srow is None:
            raise AuditError(
                f"audit design sheet.csv is missing the blind id {blind!r} for trace {tid!r}"
            )
        key_tuple = _stratum_key(krow, has_group)
        record = {
            "trace_id": tid,
            "stratum_key": key_tuple,
            "stratum": stratum_label(key_tuple),
            "prompt_id": krow.get("prompt_id"),
            "K": key_tuple[1],
            "S": key_tuple[2],
            "group": key_tuple[0],
        }
        if has_problem:
            record["problem"] = srow.get("problem", "")
        if has_reference:
            record["reference"] = srow.get("reference", "")
        if has_response:
            record["response"] = _response_text(root, srow)
        records.append(record)

    strata_keys = sorted({r["stratum_key"] for r in records}, key=_key_order)
    by_stratum: dict[StratumKey, list[dict]] = {key: [] for key in strata_keys}
    for record in records:
        by_stratum[record["stratum_key"]].append(record)
    for key in strata_keys:
        by_stratum[key].sort(key=lambda r: r["trace_id"])

    weights = np.array([len(by_stratum[key]) for key in strata_keys], dtype=float)
    caps = np.array([len(by_stratum[key]) for key in strata_keys], dtype=int)
    alloc = allocate_capped(n, weights, caps, allocation)

    rng = np.random.default_rng(seed)
    selected: list[dict] = []
    sampled_by_stratum: dict[StratumKey, int] = {}
    for key, count in zip(strata_keys, alloc):
        count = int(count)
        pool = by_stratum[key]
        if count == 0:
            sampled_by_stratum[key] = 0
            continue
        picked = rng.choice(len(pool), size=count, replace=False)
        picked_records = [pool[int(i)] for i in np.sort(picked)]
        selected.extend(picked_records)
        sampled_by_stratum[key] = count

    if selected:
        order = rng.permutation(len(selected))
        selected = [selected[int(i)] for i in order]
    blind = _blind_codes(rng, len(selected))

    sheet_rows: list[dict] = []
    key_rows: list[dict] = []
    responses: dict[str, str] = {}
    for record, code in zip(selected, blind):
        srow: dict = {"trace_id": code}
        if has_problem:
            srow["problem"] = record.get("problem", "")
        if has_reference:
            srow["reference"] = record.get("reference", "")
        if has_response:
            full = record.get("response", "")
            name = f"{code}.txt"
            responses[name] = full
            srow["response_tail"] = full[-response_tail_chars:] if response_tail_chars > 0 else ""
            srow["response_file"] = f"responses/{name}"
        srow["rater_label"] = ""
        srow["confidence"] = ""
        srow["notes"] = ""
        sheet_rows.append(srow)

        krow: dict = {
            "trace_id": record["trace_id"],
            "blind_id": code,
            "prompt_id": record["prompt_id"],
        }
        if has_group:
            krow["group"] = record["group"]
        krow["K"] = record["K"]
        krow["S"] = record["S"]
        krow["stratum"] = record["stratum"]
        key_rows.append(krow)

    sheet_cols = ["trace_id"]
    if has_problem:
        sheet_cols.append("problem")
    if has_reference:
        sheet_cols.append("reference")
    if has_response:
        sheet_cols += ["response_tail", "response_file"]
    sheet_cols += ["rater_label", "confidence", "notes"]
    key_cols = ["trace_id", "blind_id", "prompt_id"]
    if has_group:
        key_cols.append("group")
    key_cols += ["K", "S", "stratum"]
    sheet_df = pd.DataFrame(sheet_rows, columns=sheet_cols)
    key_df = pd.DataFrame(key_rows, columns=key_cols)

    strata_meta = []
    for key, count in zip(strata_keys, alloc):
        available = len(by_stratum[key])
        strata_meta.append(
            {
                "stratum": stratum_label(key),
                "key": stratum_dict(key),
                "audit_labels": int(available),
                "allocated": int(count),
                "sampled": int(sampled_by_stratum.get(key, 0)),
            }
        )
    meta = {
        "stage": "recheck",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_design_stage": source_meta.get("stage"),
        "source_corpus_digest": source_meta.get("corpus_digest"),
        "source_labels_digest": labels_digest(labels_df),
        "n_requested": n,
        "n_sampled": int(len(selected)),
        "allocation": allocation,
        "seed": int(seed),
        "response_tail_chars": int(response_tail_chars),
        "blinded": True,
        "strata": strata_meta,
    }
    warnings = []
    total_labels = int(sum(len(by_stratum[key]) for key in strata_keys))
    if len(selected) < n:
        warnings.append(
            f"Only {len(selected)} of {n} requested recheck labels could be sampled; "
            f"the audit has {total_labels} resolved labels."
        )
    if warnings:
        meta["warnings"] = warnings
    alloc_map = {
        stratum_label(key): int(count) for key, count in zip(strata_keys, alloc)
    }
    return Design(
        sheet=sheet_df,
        key=key_df,
        responses=responses,
        meta=meta,
        allocation_per_stratum=alloc_map,
    )


def _recheck_events(
    corpus: Corpus,
    labels: pd.DataFrame,
    recheck_labels: pd.DataFrame,
    look_array: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    if "trace_id" not in labels.columns or "gold" not in labels.columns:
        raise ValueError("audit labels must have trace_id and gold columns")
    audit_ids = labels["trace_id"].astype(str)
    if audit_ids.duplicated().any():
        raise ValueError("audit labels contain duplicate trace ids")
    audit_gold = {
        str(tid): int(gold)
        for tid, gold in zip(labels["trace_id"], labels["gold"])
    }
    recheck_df = validate_labels_frame(recheck_labels, "recheck labels")

    index = {key: i for i, key in enumerate(corpus.keys)}
    accepted = corpus.accepted
    if corpus.has_group:
        trace_keys = list(
            zip(accepted["group"], accepted["K"].astype(int), accepted["S"].astype(int))
        )
    else:
        trace_keys = [(None, int(k), int(s)) for k, s in zip(accepted["K"], accepted["S"])]
    trace_to_idx = {
        str(tid): index[key]
        for tid, key in zip(accepted["trace_id"].astype(str), trace_keys)
    }
    if look_array is not None:
        if len(look_array) != len(labels):
            raise ValueError("audit look assignments must match the audit labels")
        look_by_tid = {
            str(tid): int(look) for tid, look in zip(labels["trace_id"], look_array)
        }
    else:
        look_by_tid = None

    idxs: list[int] = []
    looks: list[int] = []
    mismatches: list[bool] = []
    unknown = []
    for tid, gold in zip(recheck_df["trace_id"].astype(str), recheck_df["gold"].astype(int)):
        if tid not in audit_gold or tid not in trace_to_idx:
            unknown.append(tid)
            continue
        idxs.append(trace_to_idx[tid])
        mismatches.append(int(gold) != audit_gold[tid])
        if look_by_tid is not None:
            looks.append(look_by_tid[tid])
    if unknown:
        raise ValueError(
            "recheck labels refer to trace ids that are not in the audit labels: "
            f"{unknown[:5]!r}"
        )
    idx_array = np.asarray(idxs, dtype=int)
    mismatch_array = np.asarray(mismatches, dtype=bool)
    look_result = np.asarray(looks, dtype=int) if look_by_tid is not None else None
    return idx_array, look_result, mismatch_array


def recheck_look_counts(
    corpus: Corpus,
    labels: pd.DataFrame,
    recheck_labels: pd.DataFrame,
    *,
    looks: int,
    look_array: np.ndarray,
) -> RecheckLookCounts:
    """Validate recheck labels and tabulate cumulative counts by look."""
    if isinstance(looks, bool) or not isinstance(looks, (int, np.integer)):
        raise ValueError("looks must be a whole number")
    looks = int(looks)
    if looks < 1:
        raise ValueError("looks must be positive")
    idxs, event_looks, mismatches = _recheck_events(
        corpus, labels, recheck_labels, look_array
    )
    assert event_looks is not None
    if len(event_looks) and (
        int(event_looks.min()) < 1 or int(event_looks.max()) > looks
    ):
        raise ValueError(f"audit label looks must lie between 1 and {looks}")
    m = len(corpus.keys)
    exact_rechecked = np.zeros((looks, m), dtype=int)
    exact_mismatches = np.zeros((looks, m), dtype=int)
    for idx, look, mismatch in zip(idxs, event_looks, mismatches):
        exact_rechecked[int(look) - 1, int(idx)] += 1
        if mismatch:
            exact_mismatches[int(look) - 1, int(idx)] += 1
    return RecheckLookCounts(
        n_rechecked=np.cumsum(exact_rechecked, axis=0).astype(int),
        n_mismatches=np.cumsum(exact_mismatches, axis=0).astype(int),
        total_rechecked=int(len(idxs)),
        total_mismatches=int(mismatches.sum()),
    )


def recheck_bounds_from_counts(
    counts: AuditCounts,
    n_rechecked: np.ndarray,
    n_mismatches: np.ndarray,
    *,
    audit_alpha: np.ndarray,
    recheck_alpha: np.ndarray,
) -> RecheckBounds:
    """Apply label-error widening to audit counts with calibrated alphas."""
    m = counts.m
    n_aud = counts.n.astype(int)
    x_aud = counts.x.astype(int)
    weights = counts.weights.astype(float)
    base_upper = np.ones(m, dtype=float)
    upper = np.ones(m, dtype=float)
    max_mislabels = np.zeros(m, dtype=int)
    x_adjusted = x_aud.copy()
    has_audit = n_aud > 0
    base_upper[has_audit] = hypergeom_upper(
        x_aud[has_audit], n_aud[has_audit], weights[has_audit], audit_alpha[has_audit]
    )

    for i in range(m):
        n_i = int(n_aud[i])
        if n_i == 0:
            continue
        if int(n_rechecked[i]) == 0:
            max_mislabels[i] = n_i
            x_adjusted[i] = n_i
            upper[i] = 1.0
            continue
        if int(n_rechecked[i]) > n_i:
            raise ValueError(
                f"stratum {stratum_label(counts.keys[i])!r} has more recheck labels than audit labels"
            )
        u_rate = float(
            hypergeom_upper(
                int(n_mismatches[i]),
                int(n_rechecked[i]),
                n_i,
                float(recheck_alpha[i]),
            )
        )
        u_count = int(round(u_rate * n_i))
        u_count = max(0, min(n_i, u_count))
        max_mislabels[i] = u_count
        x_adjusted[i] = min(n_i, int(x_aud[i]) + u_count)
        if x_adjusted[i] >= n_i:
            upper[i] = 1.0
        else:
            upper[i] = float(
                hypergeom_upper(
                    int(x_adjusted[i]),
                    n_i,
                    weights[i],
                    float(audit_alpha[i]),
                )
            )
    return RecheckBounds(
        upper=upper,
        base_upper=base_upper,
        audit_alpha=audit_alpha,
        recheck_alpha=recheck_alpha,
        n_rechecked=n_rechecked.astype(int).copy(),
        n_mismatches=n_mismatches.astype(int).copy(),
        max_mislabels=max_mislabels,
        x_adjusted=x_adjusted,
    )


def recheck_bounds(
    corpus: Corpus,
    counts: AuditCounts,
    labels: pd.DataFrame,
    recheck_labels: pd.DataFrame,
    *,
    delta: float,
    simultaneous: str = "bonferroni",
    share: float = 0.5,
) -> RecheckBounds:
    """Compute audit bounds adjusted for rechecked label errors.

    ``labels`` are the original resolved audit labels and ``recheck_labels``
    are the resolved labels from a fresh SRSWOR recheck of some of those
    audited traces.  ``share`` is the fraction of ``delta`` spent on the
    label-error bounds; the remaining ``1 - share`` is spent on the audit
    sampling bounds.  Strata with no recheck labels cannot have their label
    errors bounded and keep the vacuous upper bound 1.0.
    """
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if not np.isfinite(share) or not 0.0 < float(share) < 1.0:
        raise ValueError(f"recheck share must lie in (0, 1), got {share}")
    share = float(share)
    idxs, _, mismatches = _recheck_events(corpus, labels, recheck_labels)
    m = counts.m
    n_rechecked = np.bincount(idxs, minlength=m).astype(int)
    n_mismatches = np.bincount(idxs[mismatches], minlength=m).astype(int)
    audit_alpha = simultaneous_alphas(m, delta * (1.0 - share), simultaneous)
    recheck_alpha = simultaneous_alphas(m, delta * share, simultaneous)
    return recheck_bounds_from_counts(
        counts,
        n_rechecked,
        n_mismatches,
        audit_alpha=audit_alpha,
        recheck_alpha=recheck_alpha,
    )


def recheck_strata_block(bounds: RecheckBounds, counts: AuditCounts) -> list[dict]:
    """JSON-friendly per-stratum summary of the label-error adjustment."""
    rows = []
    for i in range(counts.m):
        if int(counts.n[i]) == 0:
            continue
        rows.append(
            {
                "key": stratum_dict(counts.keys[i]),
                "stratum": stratum_label(counts.keys[i]),
                "n_audited": int(counts.n[i]),
                "n_rechecked": int(bounds.n_rechecked[i]),
                "n_mismatches": int(bounds.n_mismatches[i]),
                "max_mislabels": int(bounds.max_mislabels[i]),
                "n_wrong_before": int(counts.x[i]),
                "n_wrong_adjusted": int(bounds.x_adjusted[i]),
                "alpha_audit": float(bounds.audit_alpha[i]),
                "alpha_recheck": float(bounds.recheck_alpha[i]),
                "upper_bound_before": float(bounds.base_upper[i]),
                "upper_bound_after": float(bounds.upper[i]),
            }
        )
    return rows


def recheck_block(
    bounds: RecheckBounds,
    counts: AuditCounts,
    recheck_labels: pd.DataFrame,
    *,
    delta: float,
    share: float,
    n_mismatches: int | None = None,
) -> dict:
    """Build the ``recheck`` block stored in a certificate."""
    return {
        "labels_digest": labels_digest(recheck_labels),
        "n_labels": int(len(recheck_labels)),
        "n_mismatches": (
            int(bounds.total_mismatches) if n_mismatches is None else int(n_mismatches)
        ),
        "alpha_share": float(share),
        "delta_audit": float(delta * (1.0 - share)),
        "delta_recheck": float(delta * share),
        "strata": recheck_strata_block(bounds, counts),
    }
