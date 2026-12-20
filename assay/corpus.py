"""Rollout corpora: loading, validation, and stratification.

A corpus is a table of traces, one row per generation, with a prompt id and a
binary verifier verdict. From that table Assay derives the replication
structure: K is the number of traces sampled for a prompt, S is how many of
them the verifier accepted. The unit of curation is the accepted trace, and
the strata are the cells (group, K, S).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = ("trace_id", "prompt_id", "verdict", "group")
TEXT_COLUMNS = ("problem", "reference", "response")
StratumKey = tuple[str | None, int, int]

_TRUE_WORDS = {"1", "true", "yes", "y", "t", "pass", "passed", "accepted"}
_FALSE_WORDS = {"0", "false", "no", "n", "f", "fail", "failed", "rejected"}

# Common column names seen in rollout and evaluation tables. The first match in
# each list wins, compared case-insensitively against the columns in the file.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "trace_id": ("trace_id", "trace", "id", "row_id", "example_id", "sample_id"),
    "prompt_id": ("prompt_id", "prompt", "question_id", "problem_id", "pid", "uuid"),
    "verdict": (
        "verdict",
        "accepted",
        "is_correct",
        "correct",
        "passed",
        "pass",
        "verifier_verdict",
        "ok",
    ),
    "group": ("group", "source", "dataset", "category", "domain", "topic"),
    "problem": ("problem", "question", "prompt_text", "input", "query"),
    "reference": (
        "reference",
        "answer",
        "gold_answer",
        "reference_answer",
        "ground_truth",
        "target",
    ),
    "response": (
        "response",
        "generation",
        "output",
        "completion",
        "model_response",
        "model_output",
    ),
}


def detect_columns(columns) -> dict[str, str | None]:
    """Guess which table column plays each canonical role.

    Returns a mapping from the canonical names ``trace_id``, ``prompt_id``,
    ``verdict``, ``group``, ``problem``, ``reference``, and ``response`` to the
    matching column name, or ``None`` when no alias is present. Columns are
    matched case-insensitively, in alias priority order, and a column is used
    for at most one role. Detection is a convenience for Studio and
    ``--auto-columns``; the default loader still uses the explicit names.
    """
    by_lower: dict[str, str] = {}
    for name in columns:
        key = str(name).strip().lower()
        if key not in by_lower:
            by_lower[key] = str(name)
    found: dict[str, str | None] = {}
    used: set[str] = set()
    for canonical, aliases in COLUMN_ALIASES.items():
        match = None
        for alias in aliases:
            candidate = by_lower.get(alias)
            if candidate is not None and candidate not in used:
                match = candidate
                break
        if match is not None:
            used.add(match)
        found[canonical] = match
    return found


class CorpusError(ValueError):
    """Raised when a trace table cannot be turned into a usable corpus."""


def coerce_verdict(values: pd.Series) -> pd.Series:
    """Convert a verdict column to booleans, rejecting anything ambiguous."""
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)

    def convert(value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        if pd.isna(value):
            return None
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            if value in (0, 1):
                return bool(value)
            return None
        if isinstance(value, (float, np.floating)):
            if value in (0.0, 1.0):
                return bool(int(value))
            return None
        word = str(value).strip().lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
        return None

    converted = values.map(convert)
    if converted.isna().any():
        bad = values[converted.isna()].drop_duplicates().tolist()[:5]
        raise CorpusError(f"verdict column has values that are not binary: {bad!r}")
    return converted.astype(bool)


def _id_strings(values: pd.Series, name: str) -> pd.Series:
    if values.isna().any():
        raise CorpusError(f"{name} contains missing values")
    out = values.astype(str)
    if (out.str.len() == 0).any():
        raise CorpusError(f"{name} contains empty strings")
    return out


def stratum_label(key: StratumKey) -> str:
    """Short human label for a stratum key, e.g. 'K=2,S=1' or 'olympiads|K=2,S=1'."""
    group, K, S = key
    core = f"K={K},S={S}"
    return f"{group}|{core}" if group is not None else core


def stratum_dict(key: StratumKey) -> dict:
    """JSON-friendly representation of a stratum key."""
    group, K, S = key
    out: dict = {}
    if group is not None:
        out["group"] = group
    out["K"] = int(K)
    out["S"] = int(S)
    return out


def stratum_from_dict(raw: dict) -> StratumKey:
    return (raw.get("group"), int(raw["K"]), int(raw["S"]))


@dataclass
class Corpus:
    """A validated rollout corpus with its derived strata.

    traces: one row per trace with columns trace_id, prompt_id, verdict,
        group, K, S, accepted, plus whichever text columns were supplied.
    prompts: one row per prompt with columns prompt_id, K, S, group.
    strata: one row per (group, K, S) with S >= 1, columns group, K, S,
        n_prompts, n_traces.
    """

    traces: pd.DataFrame
    prompts: pd.DataFrame
    strata: pd.DataFrame
    has_group: bool
    digest: str

    @property
    def keys(self) -> list[StratumKey]:
        return [
            (row.group, int(row.K), int(row.S))
            for row in self.strata.itertuples(index=False)
        ]

    @property
    def weights(self) -> np.ndarray:
        return self.strata["n_traces"].to_numpy(dtype=float)

    @property
    def accepted(self) -> pd.DataFrame:
        return self.traces[self.traces["accepted"]]

    @property
    def n_prompts(self) -> int:
        return int(len(self.prompts))

    @property
    def n_traces(self) -> int:
        return int(len(self.traces))

    @property
    def n_accepted(self) -> int:
        return int(self.strata["n_traces"].sum())

    def key_of_trace(self) -> pd.Series:
        """Map each trace_id to its stratum key (None for rejected traces)."""
        has_group = self.has_group
        traces = self.traces
        if has_group:
            keys = list(
                zip(
                    traces["group"].where(traces["accepted"], None),
                    traces["K"].where(traces["accepted"], -1).astype(int),
                    traces["S"].where(traces["accepted"], -1).astype(int),
                )
            )
        else:
            keys = [
                (None, int(k), int(s)) if ok else None
                for ok, k, s in zip(traces["accepted"], traces["K"], traces["S"])
            ]
        return pd.Series(keys, index=traces["trace_id"].to_numpy(), dtype=object)


def build_corpus(traces: pd.DataFrame) -> Corpus:
    """Validate a canonical trace table and derive prompt and stratum tables."""
    missing = [c for c in ("trace_id", "prompt_id", "verdict") if c not in traces.columns]
    if missing:
        raise CorpusError(f"trace table is missing required columns: {missing}")
    if len(traces) == 0:
        raise CorpusError("trace table is empty")

    df = pd.DataFrame(index=traces.index)
    df["trace_id"] = _id_strings(traces["trace_id"], "trace_id")
    df["prompt_id"] = _id_strings(traces["prompt_id"], "prompt_id")
    df["verdict"] = coerce_verdict(traces["verdict"]).to_numpy()

    if "group" in traces.columns:
        raw_group = traces["group"]
        valid = raw_group.notna() & (raw_group.astype(str).str.strip() != "")
    else:
        raw_group = pd.Series([None] * len(traces), index=traces.index, dtype=object)
        valid = pd.Series([False] * len(traces), index=traces.index)
    if bool(valid.any()):
        group = raw_group.astype(object).where(valid, "(missing)").astype(str)
        df["group"] = group.to_numpy()
        has_group = True
    else:
        df["group"] = ""
        has_group = False

    for col in TEXT_COLUMNS:
        if col in traces.columns:
            df[col] = traces[col].to_numpy()

    duplicated = df["trace_id"][df["trace_id"].duplicated()].tolist()[:5]
    if duplicated:
        raise CorpusError(f"trace_id must be unique; repeated values include {duplicated!r}")

    grouped = df.groupby("prompt_id", sort=True)
    prompts = grouped.agg(K=("trace_id", "size"), S=("verdict", "sum"), group=("group", "first"))
    if has_group:
        n_groups = grouped["group"].nunique()
        bad = n_groups[n_groups > 1]
        if len(bad):
            raise CorpusError(f"prompts with more than one group value: {bad.index.tolist()[:5]!r}")
    prompts = prompts.reset_index()
    prompts["K"] = prompts["K"].astype(int)
    prompts["S"] = prompts["S"].astype(int)
    prompts = prompts[["prompt_id", "K", "S", "group"]]

    prompt_index = prompts.set_index("prompt_id")
    df["K"] = df["prompt_id"].map(prompt_index["K"]).astype(int)
    df["S"] = df["prompt_id"].map(prompt_index["S"]).astype(int)
    df["accepted"] = df["verdict"].astype(bool)
    df["group"] = df["prompt_id"].map(prompt_index["group"]).astype(str)

    columns = ["trace_id", "prompt_id", "verdict", "group", "K", "S", "accepted"]
    columns += [c for c in TEXT_COLUMNS if c in df.columns]
    df = df[columns]

    accepted = df[df["accepted"]]
    if accepted.empty:
        raise CorpusError("no trace was accepted by the verifier; there is nothing to curate")
    strata = (
        accepted.groupby(["group", "K", "S"], sort=False)
        .agg(n_prompts=("prompt_id", "nunique"), n_traces=("trace_id", "size"))
        .reset_index()
    )
    strata["n_prompts"] = strata["n_prompts"].astype(int)
    strata["n_traces"] = strata["n_traces"].astype(int)
    strata["_order"] = strata["group"] if has_group else ""
    strata = strata.sort_values(["_order", "K", "S"]).drop(columns="_order").reset_index(drop=True)
    if not has_group:
        strata["group"] = None
    else:
        strata["group"] = strata["group"].astype(object)

    return Corpus(traces=df, prompts=prompts, strata=strata, has_group=has_group, digest=corpus_digest(df))


def corpus_digest(traces: pd.DataFrame) -> str:
    """Stable SHA-256 digest of the fields that define the corpus.

    Covers trace_id, prompt_id, verdict, and group. Text columns are left
    out: editing a prompt's whitespace should not invalidate a certificate.
    """
    order = np.argsort(traces["trace_id"].to_numpy(dtype=str), kind="stable")
    h = hashlib.sha256()
    trace_ids = traces["trace_id"].to_numpy()
    prompt_ids = traces["prompt_id"].to_numpy()
    verdicts = traces["verdict"].to_numpy()
    groups = traces["group"].to_numpy()
    for i in order:
        group = "" if groups[i] is None else str(groups[i])
        h.update(f"{trace_ids[i]}\t{prompt_ids[i]}\t{int(bool(verdicts[i]))}\t{group}\n".encode())
    return "sha256:" + h.hexdigest()


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a parquet, csv, tsv, jsonl, or json table from disk."""
    p = Path(path)
    if not p.exists():
        raise CorpusError(f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(p)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t")
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(p, lines=True)
    if suffix == ".json":
        return pd.read_json(p)
    raise CorpusError(f"unsupported table format {suffix!r}; use parquet, csv, tsv, jsonl, or json")


def load_traces(
    path: str | Path,
    *,
    prompt_col: str = "prompt_id",
    trace_col: str | None = "trace_id",
    verdict_col: str = "verdict",
    group_col: str | None = None,
    problem_col: str | None = "problem",
    reference_col: str | None = "reference",
    response_col: str | None = "response",
    auto_columns: bool = False,
) -> pd.DataFrame:
    """Load a table and rename its columns to the canonical trace schema.

    If the trace id column is absent, ids are generated as "<prompt_id>#<j>"
    where j is the position of the trace inside its prompt in file order.
    Optional text columns are carried along when they exist.

    With ``auto_columns=True``, any canonical column name that is missing from
    the table falls back to :func:`detect_columns`, so tables that use common
    aliases such as ``question``, ``answer``, ``source``, or ``uuid`` load
    without hand-written column flags. The default is unchanged: explicit
    column names only.
    """
    raw = read_table(path)
    if auto_columns:
        detected = detect_columns(raw.columns)
        if prompt_col not in raw.columns and detected["prompt_id"] is not None:
            prompt_col = detected["prompt_id"]
        if verdict_col not in raw.columns and detected["verdict"] is not None:
            verdict_col = detected["verdict"]
        if (trace_col is None or trace_col not in raw.columns) and detected["trace_id"] is not None:
            trace_col = detected["trace_id"]
        if group_col is None and detected["group"] is not None:
            group_col = detected["group"]
        if problem_col is not None and problem_col not in raw.columns and detected["problem"] is not None:
            problem_col = detected["problem"]
        if (
            reference_col is not None
            and reference_col not in raw.columns
            and detected["reference"] is not None
        ):
            reference_col = detected["reference"]
        if (
            response_col is not None
            and response_col not in raw.columns
            and detected["response"] is not None
        ):
            response_col = detected["response"]
    if prompt_col not in raw.columns:
        raise CorpusError(f"prompt column {prompt_col!r} not found; available columns: {list(raw.columns)}")
    if verdict_col not in raw.columns:
        raise CorpusError(f"verdict column {verdict_col!r} not found; available columns: {list(raw.columns)}")

    out = pd.DataFrame(index=raw.index)
    prompt_ids = _id_strings(raw[prompt_col], prompt_col)
    if trace_col is not None and trace_col in raw.columns:
        out["trace_id"] = _id_strings(raw[trace_col], trace_col)
    else:
        position = raw.reset_index(drop=True).groupby(prompt_ids.reset_index(drop=True)).cumcount()
        out["trace_id"] = (prompt_ids.reset_index(drop=True) + "#" + position.astype(str)).to_numpy()
    out["prompt_id"] = prompt_ids.to_numpy()
    out["verdict"] = raw[verdict_col].to_numpy()

    if group_col is not None:
        if group_col not in raw.columns:
            raise CorpusError(f"group column {group_col!r} not found; available columns: {list(raw.columns)}")
        out["group"] = raw[group_col].to_numpy()

    for canonical, source in (
        ("problem", problem_col),
        ("reference", reference_col),
        ("response", response_col),
    ):
        if source is not None and source in raw.columns:
            out[canonical] = raw[source].to_numpy()
    return out


def load_corpus(path: str | Path, **kwargs) -> Corpus:
    """Load a corpus from a table using :func:`load_traces`."""
    return build_corpus(load_traces(path, **kwargs))
