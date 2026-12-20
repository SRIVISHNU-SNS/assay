"""Screen accepted traces with a cheap automatic judge before a human audit.

A judge is any automatic labeler, usually a cheap model prompt, that labels
each accepted trace 1 (looks correct), 0 (looks wrong), or UNCERTAIN. Assay
never takes the judge's word for correctness. It uses the judge only to
define the pool the human audit samples from: accepted traces the judge
labels 1 are candidates for retention, and every other accepted trace is
flagged and left out of the audited pool. Human raters then label a simple
random sample without replacement from the judge-clean traces in each
stratum, and certificates bound the wrong rate of the retained judge-clean
pool with the same exact hypergeometric argument as an unscreened audit.

No assumption is made about how accurate the judge is. Judge labels are
fixed before the audit sample is drawn, so the judge-clean traces in each
stratum form a fixed finite population whatever rule produced the labels. A
judge that catches wrong traces makes the audited pool cleaner; a judge that
flags correct traces only reduces how much data can be retained; a judge
that misses errors leaves them for the human sample to find.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from assay.corpus import Corpus

JUDGE_LABEL_COLUMNS = ("judge_label", "label")
FLAGGED_UNCERTAIN = "uncertain"


@dataclass
class JudgeScreen:
    """Judge labels applied to the accepted traces of one corpus.

    labels: one row per accepted trace, sorted by trace_id, with columns
        trace_id, judge_label ("1", "0", or "uncertain"), and clean (bool).
    digest: SHA-256 over trace_id<TAB>judge_label<LF> lines of those rows.
    accepted_counts, clean_counts, flagged_counts, uncertain_counts: arrays
        aligned with the corpus stratum order.
    clean_ids: trace ids of the judge-clean accepted traces.
    """

    labels: pd.DataFrame
    digest: str
    accepted_counts: np.ndarray
    clean_counts: np.ndarray
    flagged_counts: np.ndarray
    uncertain_counts: np.ndarray
    clean_ids: frozenset[str]
    corpus_digest: str


def _parse_judge_table(judge_labels) -> pd.DataFrame:
    from assay.audit import AuditError

    if not isinstance(judge_labels, pd.DataFrame):
        try:
            judge_labels = pd.DataFrame(judge_labels)
        except Exception as exc:  # pragma: no cover - defensive, DataFrame rarely fails
            raise AuditError(
                "judge labels must be a table with trace_id and judge_label columns"
            ) from exc
    if "trace_id" not in judge_labels.columns:
        raise AuditError("judge labels need a trace_id column")
    label_col = None
    for name in JUDGE_LABEL_COLUMNS:
        if name in judge_labels.columns:
            label_col = name
            break
    if label_col is None:
        raise AuditError(
            "judge labels need a judge_label column "
            "(1 = judge says correct, 0 = wrong, UNCERTAIN = unsure)"
        )
    raw_ids = judge_labels["trace_id"]
    if raw_ids.isna().any():
        raise AuditError("judge labels contain a missing trace_id")
    ids = raw_ids.astype(str)
    if (ids.str.len() == 0).any():
        raise AuditError("judge labels contain an empty trace_id")
    if ids.duplicated().any():
        dupes = ids[ids.duplicated()].tolist()[:5]
        raise AuditError(f"judge labels repeat trace ids: {dupes!r}")
    return pd.DataFrame(
        {"trace_id": ids.to_numpy(), "raw_label": judge_labels[label_col].to_numpy()}
    )


def screen_corpus(corpus: Corpus, judge_labels) -> JudgeScreen:
    """Validate judge labels against a corpus and count judge-clean traces.

    `judge_labels` is a table with a `trace_id` column and a `judge_label`
    column (or a `label` column). Every accepted trace must appear once with
    a label parsed by the same rules as rater labels: 1/correct/true/yes and
    friends mean the judge says correct and keep the trace; 0/wrong/false/no
    and friends, and UNCERTAIN, flag the trace. Blank or missing labels are an
    error, as are trace ids not in the corpus or repeated ids. Rows for
    traces the verifier rejected are allowed and ignored.

    Passing a `JudgeScreen` that was already computed for this corpus returns
    it unchanged, so callers can screen once and reuse the result.
    """
    # Local import: assay.audit imports this module at module load time.
    from assay.audit import AuditError, normalize_label

    if isinstance(judge_labels, JudgeScreen):
        if judge_labels.corpus_digest != corpus.digest:
            raise AuditError("this judge screen was computed for a different corpus")
        return judge_labels

    table = _parse_judge_table(judge_labels)
    table_ids = table["trace_id"].tolist()
    table_raw = table["raw_label"].tolist()
    corpus_ids = set(corpus.traces["trace_id"].astype(str).tolist())
    unknown = sorted(set(table_ids) - corpus_ids)
    if unknown:
        raise AuditError(
            f"judge labels have trace ids not in the corpus: {unknown[:5]!r}"
        )

    accepted_ids = corpus.accepted["trace_id"].astype(str).tolist()
    missing = sorted(set(accepted_ids) - set(table_ids))
    if missing:
        raise AuditError(
            f"judge labels are missing {len(missing)} of {len(accepted_ids)} accepted "
            f"traces, for example {missing[:5]!r}"
        )

    raw_by_id = dict(zip(table_ids, table_raw))
    sorted_ids = sorted(accepted_ids)
    code_list = []
    clean_list = []
    for tid in sorted_ids:
        value = raw_by_id[tid]
        try:
            parsed = normalize_label(value)
        except AuditError as exc:
            raise AuditError(f"judge label for trace {tid!r} is invalid: {exc}") from exc
        if parsed is None:
            raise AuditError(
                f"judge label for trace {tid!r} is blank; every accepted trace needs "
                "1, 0, or UNCERTAIN"
            )
        if parsed == 1:
            code_list.append("1")
            clean_list.append(True)
        elif parsed == 0:
            code_list.append("0")
            clean_list.append(False)
        else:
            code_list.append(FLAGGED_UNCERTAIN)
            clean_list.append(False)
    labels = pd.DataFrame(
        {"trace_id": sorted_ids, "judge_label": code_list, "clean": clean_list}
    )

    h = hashlib.sha256()
    for tid, code in zip(sorted_ids, code_list):
        h.update(f"{tid}\t{code}\n".encode())
    digest = "sha256:" + h.hexdigest()

    keys = corpus.keys
    key_index = {key: i for i, key in enumerate(keys)}
    accepted = corpus.accepted
    if corpus.has_group:
        accepted_keys = list(
            zip(accepted["group"], accepted["K"].astype(int), accepted["S"].astype(int))
        )
    else:
        accepted_keys = [(None, int(k), int(s)) for k, s in zip(accepted["K"], accepted["S"])]
    stratum_index = np.array([key_index[k] for k in accepted_keys], dtype=int)
    code_by_id = dict(zip(sorted_ids, code_list))
    codes = [code_by_id[tid] for tid in accepted_ids]
    clean_mask = np.array([code == "1" for code in codes], dtype=bool)
    uncertain_mask = np.array([code == FLAGGED_UNCERTAIN for code in codes], dtype=bool)
    accepted_counts = np.bincount(stratum_index, minlength=len(keys)).astype(int)
    clean_counts = np.bincount(stratum_index[clean_mask], minlength=len(keys)).astype(int)
    uncertain_counts = np.bincount(stratum_index[uncertain_mask], minlength=len(keys)).astype(int)
    flagged_counts = accepted_counts - clean_counts

    return JudgeScreen(
        labels=labels,
        digest=digest,
        accepted_counts=accepted_counts,
        clean_counts=clean_counts,
        flagged_counts=flagged_counts,
        uncertain_counts=uncertain_counts,
        clean_ids=frozenset(tid for tid, clean in zip(sorted_ids, clean_list) if clean),
        corpus_digest=corpus.digest,
    )


def screening_block(screen: JudgeScreen) -> dict:
    """JSON-friendly summary of a judge screen for design metadata and certificates."""
    n_accepted = int(screen.accepted_counts.sum())
    n_clean = int(screen.clean_counts.sum())
    return {
        "labels_digest": screen.digest,
        "n_accepted": n_accepted,
        "n_clean": n_clean,
        "n_flagged": n_accepted - n_clean,
        "n_uncertain": int(screen.uncertain_counts.sum()),
        "keep_rule": "judge_label = 1",
    }
