"""Adapters from dataset specific layouts to the trace table.

The only adapter shipped today is for the OpenR1-Math-220k `default` split.
Each row there is a prompt with a list of generations and two correctness
lists (Math-Verify and an optional Llama judge). Assay's verdict for a trace
is 1 when either judge accepted it, which is how the released accepted pool
is defined.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from assay.corpus import CorpusError, read_table


def _is_true(value) -> bool:
    if value is None:
        return False
    if isinstance(value, (float,)) and math.isnan(value):
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def _as_list(value) -> list:
    """Parquet round trips give back numpy arrays, plain lists, None, or NaN."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, float) and math.isnan(value):
        return []
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return list(converted) if isinstance(converted, (list, tuple)) else []
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return []


def openr1_to_traces(df: pd.DataFrame) -> pd.DataFrame:
    """Convert an OpenR1-Math-220k prompt table into Assay's trace table."""
    for col in ("generations", "correctness_math_verify"):
        if col not in df.columns:
            raise CorpusError(f"OpenR1 table has no {col!r} column")

    rows = []
    used_ids: set[str] = set()
    for idx, record in enumerate(df.to_dict("records")):
        generations = _as_list(record.get("generations"))
        if not generations:
            continue
        uuid = record.get("uuid")
        prompt_id = None
        if uuid is not None and not (isinstance(uuid, float) and math.isnan(uuid)):
            candidate = str(uuid).strip()
            if candidate and candidate not in used_ids:
                prompt_id = candidate
        if prompt_id is None:
            prompt_id = f"row{idx}"
            bump = 1
            while prompt_id in used_ids:
                prompt_id = f"row{idx}:{bump}"
                bump += 1
        used_ids.add(prompt_id)

        mv = _as_list(record.get("correctness_math_verify"))
        ll = _as_list(record.get("correctness_llama"))
        for j, generation in enumerate(generations):
            accepted = (j < len(mv) and _is_true(mv[j])) or (j < len(ll) and _is_true(ll[j]))
            rows.append(
                {
                    "trace_id": f"{prompt_id}#{j}",
                    "prompt_id": prompt_id,
                    "verdict": bool(accepted),
                    "problem": record.get("problem"),
                    "reference": record.get("answer"),
                    "response": generation,
                }
            )
    if not rows:
        raise CorpusError("OpenR1 table produced no traces")
    return pd.DataFrame(rows)


def convert_openr1(input_path: str | Path, output_path: str | Path, limit: int | None = None) -> pd.DataFrame:
    """Read an OpenR1 shard, convert it, and write the normalized trace table."""
    raw = read_table(input_path)
    if limit is not None:
        raw = raw.head(limit)
    traces = openr1_to_traces(raw)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".parquet":
        traces.to_parquet(out, index=False)
    elif suffix in (".jsonl", ".ndjson"):
        traces.to_json(out, orient="records", lines=True, force_ascii=False)
    elif suffix == ".csv":
        traces.to_csv(out, index=False)
    else:
        raise CorpusError(f"unsupported output format {suffix!r}; use parquet, jsonl, or csv")
    return traces
