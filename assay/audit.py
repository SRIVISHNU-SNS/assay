"""Sampling designs and label ingestion for gold audits.

A design file is a blinded sheet plus a private key. The sheet carries trace
text, a random blind id, and empty label columns; the key maps each blind id
to the real trace and its stratum. The separation is the whole point: a rater
should not know whether the verifier accepted the trace alongside another
one, what the verifier said, or which dataset row the trace came from.

Within each stratum the design draws a simple random sample of accepted
traces without replacement. That is the design the bounds in `assay.certify`
are exact for: for a finite pool of W traces containing D wrong ones, the
number of wrong traces in a simple random sample of size n is hypergeometric,
and `assay.stats.hypergeom_upper` inverts that law directly.

When judge labels are supplied, the pool for each stratum is the accepted
traces the judge labeled 1. The judge only defines that finite pool: the sample
is still a simple random sample without replacement from the judge-clean
traces, and no assumption is made about how accurate the judge is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from assay.corpus import Corpus, StratumKey, stratum_dict, stratum_label
from assay.format import pct, table
from assay.judge import JudgeScreen, screen_corpus, screening_block
from assay.stats import cohen_kappa, cp_lower, cp_upper


class AuditError(ValueError):
    """Raised when a design or a set of rater sheets is not usable."""


MISSING = None
UNCERTAIN = "uncertain"

_LABEL_ONE = {"1", "1.0", "correct", "true", "yes", "y", "pass", "passed", "accepted"}
_LABEL_ZERO = {"0", "0.0", "incorrect", "wrong", "false", "no", "n", "fail", "failed", "rejected"}
_LABEL_UNCERTAIN = {"uncertain", "unsure", "?", "can't tell", "cannot tell"}


def normalize_label(value):
    """Parse one rater entry into 1, 0, 'uncertain', or None for a blank."""
    if value is None:
        return MISSING
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return MISSING
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, (int, np.integer)):
        if value in (0, 1):
            return int(value)
        raise AuditError(f"unrecognized label {value!r}; use 1, 0, UNCERTAIN, or leave blank")
    if isinstance(value, (float, np.floating)) and float(value) in (0.0, 1.0):
        return int(value)
    text = str(value).strip().lower()
    if text == "" or text == "nan":
        return MISSING
    if text in _LABEL_ONE:
        return 1
    if text in _LABEL_ZERO:
        return 0
    if text in _LABEL_UNCERTAIN:
        return UNCERTAIN
    raise AuditError(f"unrecognized label {value!r}; use 1, 0, UNCERTAIN, or leave blank")


def allocate(n: int, weights, method: str = "equal") -> np.ndarray:
    """Split n labels over items with the given weights.

    equal: every item gets the same number, with the remainder going to the
        largest weights.
    proportional: n * w / sum(w), rounded by largest remainder.
    sqrt: n * sqrt(w) / sum(sqrt(w)), rounded by largest remainder.
    Proportional and sqrt allocations give every item at least one label
    whenever n is at least the number of items.
    """
    w = np.asarray(weights, dtype=float)
    m = len(w)
    if m == 0:
        return np.zeros(0, dtype=int)
    if n < 0:
        raise AuditError("number of labels cannot be negative")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise AuditError("allocation weights must be finite and nonnegative")
    if method not in ("equal", "proportional", "sqrt"):
        raise AuditError(f"unknown allocation method {method!r}; use equal, proportional, or sqrt")
    if n == 0:
        return np.zeros(m, dtype=int)
    if method == "equal":
        out = np.full(m, n // m, dtype=int)
        order = np.argsort(-w, kind="stable")
        for i in order[: n % m]:
            out[i] += 1
    else:
        if w.sum() <= 0:
            raise AuditError("proportional and sqrt allocation need positive total weight")
        shape = w if method == "proportional" else np.sqrt(w)
        share = shape / shape.sum()
        raw = n * share
        out = np.floor(raw).astype(int)
        remainder = n - int(out.sum())
        order = np.argsort(-(raw - out), kind="stable")
        for i in order[:remainder]:
            out[i] += 1
        if n >= m:
            for i in np.flatnonzero(out == 0):
                donor = int(np.argmax(out))
                out[donor] -= 1
                out[i] = 1
    return out


def allocate_capped(n: int, weights: np.ndarray, caps: np.ndarray, method: str) -> np.ndarray:
    """Allocate n labels without exceeding each item's cap."""
    alloc = np.zeros(len(weights), dtype=int)
    remaining = int(n)
    while remaining > 0:
        room = caps - alloc
        active = room > 0
        if not active.any():
            break
        idx = np.flatnonzero(active)
        proposed = allocate(remaining, weights[idx], method)
        proposed = np.minimum(proposed, room[idx])
        if proposed.sum() == 0:
            break
        alloc[idx] += proposed
        remaining = int(n - alloc.sum())
    return alloc


def _blind_codes(rng: np.random.Generator, count: int) -> list[str]:
    """Random 8 character hex ids, unique within one design."""
    codes: list[str] = []
    seen: set[str] = set()
    while len(codes) < count:
        code = rng.bytes(4).hex()
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def _is_blank(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _normalize_seed_pool(seed_items) -> pd.DataFrame:
    """Validate seed items: problem, response, gold in {0, 1}, optional reference."""
    if not isinstance(seed_items, pd.DataFrame):
        try:
            seed_items = pd.DataFrame(seed_items)
        except Exception as exc:
            raise AuditError(
                "seed items must be a table with problem, response, and gold columns"
            ) from exc
    missing = [c for c in ("problem", "response", "gold") if c not in seed_items.columns]
    if missing:
        raise AuditError(f"seed items are missing required columns: {missing}")
    if len(seed_items) == 0:
        raise AuditError("seed items table has no rows")
    pool = pd.DataFrame(index=range(len(seed_items)))
    for column in ("problem", "response"):
        values = []
        for i, value in enumerate(seed_items[column].tolist()):
            if _is_blank(value) or str(value).strip() == "":
                raise AuditError(f"seed item {i} has an empty {column}")
            values.append(str(value))
        pool[column] = values
    if "reference" in seed_items.columns:
        pool["reference"] = [
            "" if _is_blank(value) else str(value) for value in seed_items["reference"].tolist()
        ]
    golds = []
    for i, value in enumerate(seed_items["gold"].tolist()):
        try:
            gold = normalize_label(value)
        except AuditError as exc:
            raise AuditError(f"seed item {i} has an invalid gold label {value!r}") from exc
        if gold not in (0, 1):
            raise AuditError(f"seed item {i} needs gold 1 (correct) or 0 (wrong), got {value!r}")
        golds.append(int(gold))
    pool["gold"] = golds
    return pool


@dataclass
class Design:
    sheet: pd.DataFrame
    key: pd.DataFrame
    responses: dict[str, str]
    meta: dict
    allocation_per_stratum: dict[str, int] = field(default_factory=dict)


def _split_looks(total: int, looks: int) -> list[int]:
    """Split a stratum's label budget over looks as evenly as possible."""
    base, rem = divmod(int(total), int(looks))
    return [base + (1 if j < rem else 0) for j in range(int(looks))]


def design_audit(
    corpus: Corpus,
    n: int,
    *,
    allocation: str = "equal",
    seed: int = 0,
    response_tail_chars: int = 3000,
    target_keys: list[StratumKey] | None = None,
    exclude_trace_ids: set[str] | None = None,
    stage: str = "audit",
    extra_meta: dict | None = None,
    seed_items: pd.DataFrame | None = None,
    n_seeds: int | None = None,
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
    looks: int | None = None,
) -> Design:
    """Draw a blinded stratified audit sample from the accepted traces.

    Each target stratum contributes a simple random sample without
    replacement of its accepted traces, with the stratum sample sizes set by
    `allocation`. Two sampled traces may come from the same prompt; sampling
    traces directly is what keeps the sample uniform over the accepted pool
    even when errors cluster within a prompt. Traces in `exclude_trace_ids`
    are left out of the pool before sampling, which is how a certification
    sample is kept disjoint from a pilot sample.

    The sheet identifies each row by a random 8 character blind id. The key
    maps blind ids to real trace ids, prompts, and strata, and must not be
    given to raters.

    `seed_items` is an optional table with `problem`, `response`, and `gold`
    columns (1 correct, 0 wrong) and optionally `reference`. Seed items are
    shuffled into the same sheet under the same kind of blind id as the audit
    sample, so a rater cannot tell them apart. They are drawn without
    replacement from the pool (`n_seeds` of them, or all of them when
    `n_seeds` is None) and marked only in the private key. Their labels are
    not part of the resolved audit labels; `ingest_labels` scores raters
    against them as a check. The audit sample itself is drawn exactly as it
    would be without seeds.

    `judge_labels` is an optional table with `trace_id` and `judge_label`
    columns, or a `JudgeScreen` already computed for this corpus. When given,
    only accepted traces labeled 1 by the judge are in the sampling pool;
    allocation weights are the per-stratum judge-clean counts. The judge
    screen is recorded in `design.json` and does not change the sheet or key
    columns.

    `looks` pre-registers a group-sequential audit with that many looks. The
    audit sample is drawn exactly as before, then within each stratum the
    sampled traces are randomly ordered and split into `looks` batches. The
    private key gains a `look` column (1 through `looks`) and `ingest_labels`
    carries it into the resolved labels. For every look k, the labels with
    look <= k form a simple random sample without replacement of the same
    size, so `run_sequential` can bound each look exactly. Neither the sheet
    nor the rater packet changes: raters never see the look.
    """
    if n <= 0:
        raise AuditError("number of labels must be positive")
    if response_tail_chars < 0:
        raise AuditError("response_tail_chars must be nonnegative")
    if looks is not None:
        if isinstance(looks, bool) or not isinstance(looks, (int, np.integer)):
            raise AuditError("looks must be a whole number")
        looks = int(looks)
        if looks < 1:
            raise AuditError("looks must be positive")

    screen = screen_corpus(corpus, judge_labels) if judge_labels is not None else None

    seed_pool = None
    n_plant = 0
    if seed_items is None:
        if n_seeds is not None:
            raise AuditError("n_seeds is only used together with seed_items")
    else:
        seed_pool = _normalize_seed_pool(seed_items)
        if n_seeds is None:
            n_plant = len(seed_pool)
        else:
            if isinstance(n_seeds, bool) or not isinstance(n_seeds, (int, np.integer)):
                raise AuditError("n_seeds must be a whole number")
            n_plant = int(n_seeds)
            if n_plant <= 0:
                raise AuditError("n_seeds must be positive")
            if n_plant > len(seed_pool):
                raise AuditError(
                    f"n_seeds={n_plant} is larger than the seed pool ({len(seed_pool)} items)"
                )

    keys = corpus.keys
    weights = (
        screen.clean_counts.astype(float) if screen is not None else corpus.weights
    )
    if target_keys is None:
        target = np.ones(len(keys), dtype=bool)
    else:
        wanted = set(target_keys)
        target = np.array([k in wanted for k in keys], dtype=bool)
        if not target.any():
            raise AuditError("no target stratum exists in this corpus")
    excluded = set(exclude_trace_ids or ())

    accepted = corpus.accepted
    if screen is not None:
        accepted = accepted[accepted["trace_id"].astype(str).isin(screen.clean_ids)]
    accepted = accepted[~accepted["trace_id"].astype(str).isin(excluded)]
    if corpus.has_group:
        accepted_keys = list(zip(accepted["group"], accepted["K"].astype(int), accepted["S"].astype(int)))
    else:
        accepted_keys = [(None, int(k), int(s)) for k, s in zip(accepted["K"], accepted["S"])]

    rng = np.random.default_rng(seed)
    sampled_frames: list[pd.DataFrame] = []
    target_idx = np.flatnonzero(target)
    sub_weights = weights[target_idx]
    caps = np.zeros(len(target_idx), dtype=int)
    available: list[pd.DataFrame] = []
    for j, i in enumerate(target_idx):
        rows = [r for r, key in enumerate(accepted_keys) if key == keys[i]]
        pool = accepted.iloc[rows]
        available.append(pool)
        caps[j] = len(pool)
    alloc = allocate_capped(n, sub_weights, caps, allocation)

    sheet_cols = ["trace_id"]
    if "problem" in accepted.columns:
        sheet_cols.append("problem")
    if "reference" in accepted.columns:
        sheet_cols.append("reference")
    has_response = "response" in accepted.columns or (
        seed_pool is not None and "response" in seed_pool.columns
    )
    if has_response:
        sheet_cols += ["response_tail", "response_file"]
    sheet_cols += ["rater_label", "confidence", "notes"]
    key_cols = ["trace_id", "blind_id", "prompt_id"]
    if corpus.has_group:
        key_cols.append("group")
    key_cols += ["K", "S", "stratum"]
    if looks is not None:
        key_cols.append("look")

    if alloc.sum() == 0 and n_plant == 0:
        meta = {
            "stage": stage,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_digest": corpus.digest,
            "n_requested": int(n),
            "n_sampled": 0,
            "n_seeds": 0,
            "allocation": allocation,
            "seed": int(seed),
            "blinded": True,
            "strata": [],
        }
        warnings = []
        if int(n) > 0:
            warnings.append(
                "No accepted traces were available for the requested target; the design contains 0 sampled labels."
            )
        if warnings:
            meta["warnings"] = warnings
        if looks is not None:
            meta["looks"] = int(looks)
        if screen is not None:
            meta["screening"] = screening_block(screen)
        meta.update(extra_meta or {})
        alloc_map = {stratum_label(keys[i]): 0 for i in target_idx}
        return Design(pd.DataFrame(columns=sheet_cols), pd.DataFrame(columns=key_cols), {}, meta, alloc_map)

    if alloc.sum() == 0:
        sample = accepted.iloc[0:0].copy()
        if looks is not None:
            sample["_look"] = pd.Series(dtype=float)
    else:
        for j in range(len(target_idx)):
            k = int(alloc[j])
            if k == 0:
                continue
            pool = available[j].reset_index(drop=True)
            picked = rng.choice(len(pool), size=k, replace=False)
            if looks is not None:
                picked = rng.permutation(picked)
                frame = pool.iloc[picked].copy().reset_index(drop=True)
                look_values: list[int] = []
                for look_no, count in enumerate(_split_looks(k, looks), start=1):
                    look_values.extend([look_no] * count)
                frame["_look"] = look_values
            else:
                frame = pool.iloc[np.sort(picked)]
            sampled_frames.append(frame)

        sample = pd.concat(sampled_frames, ignore_index=True)
        order = rng.permutation(len(sample))
        sample = sample.iloc[order].reset_index(drop=True)

    real_n = len(sample)
    sample = sample.assign(_is_seed=0, _seed_gold=np.nan)
    if looks is not None and "_look" not in sample.columns:
        sample["_look"] = np.nan
    if n_plant:
        picked_seeds = rng.choice(len(seed_pool), size=n_plant, replace=False)
        seed_rows = seed_pool.iloc[picked_seeds].copy().reset_index(drop=True)
        seed_rows["trace_id"] = [f"seed:{int(i):05d}" for i in picked_seeds]
        seed_rows["prompt_id"] = seed_rows["trace_id"].to_numpy()
        seed_rows["_seed_gold"] = seed_rows.pop("gold").astype(int).to_numpy()
        seed_rows["_is_seed"] = 1
        if looks is not None:
            seed_rows["_look"] = np.nan
        combined = pd.concat([sample, seed_rows], ignore_index=True)
        combined = combined.iloc[rng.permutation(len(combined))].reset_index(drop=True)
        if combined["trace_id"].astype(str).duplicated().any():
            raise AuditError(
                "seed trace ids collide with corpus trace ids (seed ids start with 'seed:')"
            )
    else:
        combined = sample
    blind = _blind_codes(rng, len(combined))

    sheet = pd.DataFrame({"trace_id": blind})
    if "problem" in combined.columns:
        sheet["problem"] = combined["problem"].to_numpy()
    if "reference" in combined.columns:
        sheet["reference"] = combined["reference"].to_numpy()
    responses: dict[str, str] = {}
    if has_response:
        tails = []
        files = []
        for code, text in zip(blind, combined["response"]):
            full = "" if _is_blank(text) else str(text)
            name = f"{code}.txt"
            responses[name] = full
            tails.append(full[-response_tail_chars:] if response_tail_chars > 0 else "")
            files.append(f"responses/{name}")
        sheet["response_tail"] = tails
        sheet["response_file"] = files
    sheet["rater_label"] = ""
    sheet["confidence"] = ""
    sheet["notes"] = ""

    is_seed = combined["_is_seed"].to_numpy().astype(bool)
    key_data = {
        "trace_id": combined["trace_id"].astype(str).to_numpy(),
        "blind_id": blind,
        "prompt_id": combined["prompt_id"].to_numpy(),
    }
    if corpus.has_group:
        key_data["group"] = [
            None if flag else g for flag, g in zip(is_seed, combined["group"].tolist())
        ]
    k_values: list[object] = []
    s_values: list[object] = []
    strata_col: list[str] = []
    for idx in range(len(combined)):
        if is_seed[idx]:
            k_values.append(None)
            s_values.append(None)
            strata_col.append("seed")
            continue
        k = int(combined["K"].iloc[idx])
        s = int(combined["S"].iloc[idx])
        k_values.append(k)
        s_values.append(s)
        g = combined["group"].iloc[idx] if corpus.has_group else None
        strata_col.append(stratum_label((g, k, s)))
    key_data["K"] = k_values
    key_data["S"] = s_values
    key_data["stratum"] = strata_col
    if looks is not None:
        look_column: list[object] = []
        for idx in range(len(combined)):
            if is_seed[idx]:
                look_column.append(None)
            else:
                value = combined["_look"].iloc[idx]
                look_column.append(None if _is_blank(value) else int(value))
        key_data["look"] = look_column
    key = pd.DataFrame(key_data)
    if n_plant:
        key["is_seed"] = is_seed.astype(int)
        key["seed_gold"] = [
            int(gold) if flag else None
            for flag, gold in zip(is_seed, combined["_seed_gold"].tolist())
        ]

    strata_meta = []
    for j, i in enumerate(target_idx):
        row = {
            "stratum": stratum_label(keys[i]),
            "key": stratum_dict(keys[i]),
            "weight": int(round(weights[i])),
            "prompts_in_stratum": int(corpus.strata.iloc[i]["n_prompts"]),
            "available_traces": int(caps[j]),
            "allocated": int(alloc[j]),
        }
        if screen is not None:
            row["n_accepted"] = int(screen.accepted_counts[i])
            row["n_flagged"] = int(screen.flagged_counts[i])
        if looks is not None:
            row["allocated_by_look"] = _split_looks(int(alloc[j]), looks)
        strata_meta.append(row)
    meta = {
        "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_digest": corpus.digest,
        "n_requested": int(n),
        "n_sampled": int(real_n),
        "n_seeds": int(n_plant),
        "allocation": allocation,
        "seed": int(seed),
        "response_tail_chars": int(response_tail_chars),
        "excluded_trace_ids": int(len(excluded)),
        "blinded": True,
        "strata": strata_meta,
    }
    warnings = []
    if int(real_n) < int(n):
        if int(real_n) == 0:
            warnings.append(
                "No accepted traces were available for the requested target; the design contains 0 sampled labels."
            )
        else:
            warnings.append(
                f"Only {int(real_n)} of {int(n)} requested labels could be sampled; the target pool was smaller than requested."
            )
    if warnings:
        meta["warnings"] = warnings
    if looks is not None:
        meta["looks"] = int(looks)
    if n_plant:
        planted = [int(gold) for flag, gold in zip(is_seed, combined["_seed_gold"].tolist()) if flag]
        meta["seed_planting"] = {
            "pool_size": int(len(seed_pool)),
            "n_planted": int(n_plant),
            "n_correct": int(sum(planted)),
            "n_wrong": int(n_plant - sum(planted)),
        }
    if screen is not None:
        meta["screening"] = screening_block(screen)
    meta.update(extra_meta or {})
    alloc_map = {stratum_label(keys[i]): int(alloc[j]) for j, i in enumerate(target_idx)}
    return Design(sheet=sheet, key=key, responses=responses, meta=meta, allocation_per_stratum=alloc_map)


RATER_INSTRUCTIONS = """# Rater instructions

Thank you for helping with this audit. You will label a sample of model
responses. Your labels are used to measure how often an automatic verifier is
wrong, so they need to be made independently and carefully.

## Files

- `rater.html`: open this in any browser (double-click; it works offline). It
  shows one item at a time, saves your work in the browser, and exports
  `sheet.csv` when you are done. This is the easiest way to label.
- `sheet.csv`: the same items as a spreadsheet, one row per item. Fill in
  `rater_label`, and optionally `confidence` (`high`, `medium`, `low`) and
  `notes`.
- `responses/`: full response text for each item, named after its trace id.
  The sheet shows only the last part of each response.

The `trace_id` values are random codes assigned for this audit. They carry
no information about the trace or the automatic verifier. Some items may be
included to check labeling consistency. They look like every other item and
the same rules apply, so label them the same way.

Do not open any other files you were sent by mistake (in particular, a key
file). If you receive one, tell the organizer without reading it.

## Labels

Put one of these in `rater_label` for every row:

- `1`: the response's final answer is correct for the problem.
- `0`: the final answer is wrong, missing, or contradictory.
- `UNCERTAIN`: you genuinely cannot decide from the problem and response.

Use `UNCERTAIN` sparingly. If you can decide with reasonable confidence,
choose `0` or `1`.

## How to judge

- Judge the final answer, not the style of the reasoning. A correct answer
  with messy reasoning is a 1. A wrong answer with confident reasoning is a 0.
- Equivalent forms count as correct: `1/2`, `0.5`, and `\\frac{1}{2}` are the
  same answer. Harmless differences in units or notation do not matter unless
  the problem asks for a specific form.
- A reference answer is provided when the dataset has one. It is not
  guaranteed to be right. Judge the mathematics yourself and note any
  suspected key errors in `notes`.
- If the problem asks for several values, all required values must be present
  and correct. If the response gives conflicting final answers and does not
  resolve them, label 0.
- If there is no boxed answer, read the response. A clear final answer in
  ordinary text can still earn a 1.
- Do not use an AI chatbot to produce labels. A calculator or computer
  algebra system for checking arithmetic is fine; mention any tool use in
  `notes`.

## Independence

- Do not look at another rater's sheet or discuss individual items with them
  until both sheets are returned.
- Try not to guess what the automatic verifier said. Your job is the
  mathematical correctness of the response, nothing else.

When you are done, save the sheet as CSV, check that every row has a
`rater_label`, and return it to the organizer without renaming or deleting
trace ids. If you used `rater.html`, click "Download sheet.csv" and return
that file; it has exactly the columns the organizer expects.
"""


def write_design(design: Design, out_dir: str | Path) -> dict[str, str]:
    """Write sheet.csv, key.csv, design.json, responses/, and instructions."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    design.sheet.to_csv(out / "sheet.csv", index=False)
    paths["sheet"] = str(out / "sheet.csv")
    design.key.to_csv(out / "key.csv", index=False)
    paths["key"] = str(out / "key.csv")
    with open(out / "design.json", "w", encoding="utf-8") as fh:
        json.dump(design.meta, fh, indent=2)
    paths["design"] = str(out / "design.json")
    if design.responses:
        resp_dir = out / "responses"
        resp_dir.mkdir(exist_ok=True)
        for name, text in design.responses.items():
            (resp_dir / name).write_text(text, encoding="utf-8")
        paths["responses"] = str(resp_dir)
    (out / "RATER_INSTRUCTIONS.md").write_text(RATER_INSTRUCTIONS, encoding="utf-8")
    paths["instructions"] = str(out / "RATER_INSTRUCTIONS.md")
    # A self-contained offline rater app. It is an extra convenience file, so
    # the returned path dictionary keeps its long-standing keys unchanged.
    from assay.rater import rater_html

    (out / "rater.html").write_text(rater_html(design), encoding="utf-8")
    return paths


def _key_seed_flags(key: pd.DataFrame) -> list[bool]:
    """Read the optional is_seed column of a key file as booleans."""
    if "is_seed" not in key.columns:
        if "seed_gold" in key.columns:
            raise AuditError("key has seed_gold but no is_seed column")
        return [False] * len(key)
    flags: list[bool] = []
    for i, value in enumerate(key["is_seed"].tolist()):
        if isinstance(value, (bool, np.bool_)):
            flags.append(bool(value))
            continue
        number = None
        if not _is_blank(value):
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = None
        if number == 0.0:
            flags.append(False)
        elif number == 1.0:
            flags.append(True)
        else:
            raise AuditError(f"key row {i} has is_seed={value!r}; expected 0 or 1")
    return flags


def _key_seed_golds(key: pd.DataFrame, flags: list[bool]) -> list[int | None]:
    """Read the known gold labels of seed rows in a key file."""
    if any(flags) and "seed_gold" not in key.columns:
        raise AuditError("key marks seed rows but has no seed_gold column")
    if "seed_gold" not in key.columns:
        return [None] * len(key)
    golds: list[int | None] = []
    for i, (flag, value) in enumerate(zip(flags, key["seed_gold"].tolist())):
        if not flag:
            golds.append(None)
            continue
        try:
            gold = normalize_label(value)
        except AuditError as exc:
            raise AuditError(f"key row {i} has an invalid seed_gold {value!r}") from exc
        if gold not in (0, 1):
            raise AuditError(f"key row {i} needs seed_gold 1 (correct) or 0 (wrong), got {value!r}")
        golds.append(int(gold))
    return golds


def _score_seed_rater(
    seed_map: dict[str, int], sheet_answers: dict[str, object], uncertain_as: str
) -> dict:
    """Compare one rater's answers on seeded items with their known labels."""
    n_scored = 0
    n_correct_calls = 0
    n_uncertain = 0
    n_missing = 0
    misses = 0
    wrong_seeds = 0
    false_alarms = 0
    correct_seeds = 0
    for sheet_tid, gold in seed_map.items():
        raw = sheet_answers.get(sheet_tid, MISSING)
        if raw is MISSING:
            n_missing += 1
            continue
        if raw == UNCERTAIN:
            n_uncertain += 1
            if uncertain_as == "wrong":
                raw = 0
            elif uncertain_as == "correct":
                raw = 1
            else:
                continue
        n_scored += 1
        if gold == 0:
            wrong_seeds += 1
            if raw == 1:
                misses += 1
        else:
            correct_seeds += 1
            if raw == 0:
                false_alarms += 1
        if raw == gold:
            n_correct_calls += 1
    accuracy = n_correct_calls / n_scored if n_scored else None
    accuracy_ci = None
    if n_scored:
        accuracy_ci = [
            cp_lower(n_correct_calls, n_scored, 0.025),
            cp_upper(n_correct_calls, n_scored, 0.025),
        ]
    return {
        "n_seeds": len(seed_map),
        "n_scored": n_scored,
        "n_uncertain": n_uncertain,
        "n_missing": n_missing,
        "accuracy": accuracy,
        "accuracy_ci95": accuracy_ci,
        "misses": misses,
        "wrong_seeds": wrong_seeds,
        "miss_rate": misses / wrong_seeds if wrong_seeds else None,
        "miss_rate_upper95": cp_upper(misses, wrong_seeds, 0.05) if wrong_seeds else None,
        "false_alarms": false_alarms,
        "correct_seeds": correct_seeds,
        "false_alarm_rate": false_alarms / correct_seeds if correct_seeds else None,
        "false_alarm_rate_upper95": (
            cp_upper(false_alarms, correct_seeds, 0.05) if correct_seeds else None
        ),
    }


def _seed_check_warnings(name: str, check: dict, uncertain_as: str) -> list[str]:
    warnings: list[str] = []
    if check["n_missing"]:
        warnings.append(
            f"{name}: {check['n_missing']} of {check['n_seeds']} seeded items had no label; "
            "seed statistics use the remaining items."
        )
    if uncertain_as == "exclude" and check["n_uncertain"]:
        warnings.append(
            f"{name}: {check['n_uncertain']} seeded items were marked UNCERTAIN and left out of "
            "seed scoring."
        )
    if check["n_scored"] == 0:
        warnings.append(f"{name}: no seeded items could be scored, so seed accuracy is unknown.")
        return warnings
    if check["wrong_seeds"] == 0:
        warnings.append(f"{name}: no wrong seeded items were scored, so misses cannot be estimated.")
    elif check["wrong_seeds"] < 5:
        warnings.append(
            f"{name}: only {check['wrong_seeds']} wrong seeded items were scored; the miss rate "
            "is too imprecise to rely on."
        )
    if check["correct_seeds"] == 0:
        warnings.append(
            f"{name}: no correct seeded items were scored, so false alarms cannot be estimated."
        )
    elif check["correct_seeds"] < 5:
        warnings.append(
            f"{name}: only {check['correct_seeds']} correct seeded items were scored; the "
            "false-alarm rate is too imprecise to rely on."
        )
    lower = check["accuracy_ci95"][0]
    if lower < 0.9:
        warnings.append(
            f"{name}: the 95% confidence interval for seed accuracy starts at {lower:.3f}, "
            "below 0.90."
        )
    return warnings


def _prepare_sheet(df: pd.DataFrame, role: str, key_ids: set[str]) -> dict[str, object]:
    if "trace_id" not in df.columns:
        raise AuditError(f"{role} sheet has no trace_id column")
    label_col = None
    for name in ("rater_label", "label", "gold"):
        if name in df.columns:
            label_col = name
            break
    if label_col is None:
        raise AuditError(f"{role} sheet has no rater_label column")
    ids = df["trace_id"].astype(str)
    if ids.duplicated().any():
        dupes = ids[ids.duplicated()].tolist()[:5]
        raise AuditError(f"{role} sheet repeats trace ids: {dupes!r}")
    unknown = sorted(set(ids) - key_ids)
    if unknown:
        raise AuditError(f"{role} sheet has trace ids that are not in the key: {unknown[:5]!r}")
    return {tid: normalize_label(val) for tid, val in zip(ids, df[label_col])}


def ingest_labels(
    key: pd.DataFrame,
    rater_a: pd.DataFrame,
    rater_b: pd.DataFrame | None = None,
    adjudication: pd.DataFrame | None = None,
    *,
    uncertain_as: str = "wrong",
    allow_unresolved: bool = False,
) -> IngestResult:
    """Turn filled rater sheets into a clean table of gold labels.

    Accepts one rater, or two raters plus an optional adjudication sheet.
    Sheets use the blind ids printed in `sheet.csv`; the key maps them back
    to real trace ids, which is what the returned labels carry. For
    adjudication, either the blind id or the real trace id is accepted.

    UNCERTAIN entries are converted by `uncertain_as` before comparison:
    "wrong" maps them to 0 (conservative for a risk bound), "correct" maps
    them to 1, and "exclude" leaves them unresolved. Items where two raters
    still disagree, or where no usable label exists, raise an error unless
    `allow_unresolved` is set, in which case they are dropped and counted.

    If the key marks seeded check items (`is_seed` and `seed_gold` columns,
    added by `design_audit` when seed items are planted), those rows are not
    resolved into labels. Instead each rater's answers on them are scored
    against their known gold labels, reported under `seed_check`, and never
    raise the unresolved-items error.
    """
    if "trace_id" not in key.columns:
        raise AuditError("key file has no trace_id column")
    if uncertain_as not in ("wrong", "correct", "exclude"):
        raise AuditError("uncertain_as must be 'wrong', 'correct', or 'exclude'")
    real_ids = key["trace_id"].astype(str).tolist()
    if len(set(real_ids)) != len(real_ids):
        raise AuditError("key file repeats trace ids")
    if len(real_ids) == 0:
        raise AuditError("key file has no rows")
    seed_flags = _key_seed_flags(key)
    seed_golds = _key_seed_golds(key, seed_flags)
    n_seed_key = sum(seed_flags)

    if "blind_id" in key.columns:
        sheet_ids = key["blind_id"].astype(str).tolist()
        if any(b.strip() == "" or b.lower() == "nan" for b in sheet_ids):
            raise AuditError("key file has missing blind ids")
        if len(set(sheet_ids)) != len(sheet_ids):
            raise AuditError("key file repeats blind ids")
        if set(sheet_ids) & set(real_ids):
            raise AuditError("blind ids must differ from real trace ids")
    else:
        # A key written by hand, without blinding, uses real trace ids on the sheet.
        sheet_ids = real_ids
    allowed_sheet = set(sheet_ids)
    to_real = dict(zip(sheet_ids, real_ids))
    to_sheet = dict(zip(real_ids, sheet_ids))

    has_look = "look" in key.columns
    look_map: dict[str, int] = {}
    if has_look:
        for i, (sheet_tid, flag, value) in enumerate(
            zip(sheet_ids, seed_flags, key["look"].tolist())
        ):
            if flag:
                continue
            if _is_blank(value):
                raise AuditError(f"key row {i} has no look value")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise AuditError(f"key row {i} has an invalid look {value!r}") from exc
            if not np.isfinite(number) or number != int(number) or int(number) < 1:
                raise AuditError(f"key row {i} has an invalid look {value!r}; expected a positive whole number")
            look_map[sheet_tid] = int(number)

    a_map = _prepare_sheet(rater_a, "rater A", allowed_sheet)
    two_raters = rater_b is not None
    b_map = _prepare_sheet(rater_b, "rater B", allowed_sheet) if two_raters else {}
    seed_map: dict[str, int] = {}
    for sheet_tid, flag, gold in zip(sheet_ids, seed_flags, seed_golds):
        if flag:
            seed_map[sheet_tid] = int(gold)
    adj_map: dict[str, int] = {}
    if adjudication is not None:
        if "trace_id" not in adjudication.columns:
            raise AuditError("adjudication sheet has no trace_id column")
        adj_col = None
        for name in ("adjudicated_label", "gold", "label"):
            if name in adjudication.columns:
                adj_col = name
                break
        if adj_col is None:
            raise AuditError("adjudication sheet has no adjudicated_label column")
        adj_ids = adjudication["trace_id"].astype(str).tolist()
        if len(set(adj_ids)) != len(adj_ids):
            raise AuditError("adjudication sheet repeats trace ids")
        for tid, val in zip(adj_ids, adjudication[adj_col]):
            if tid not in allowed_sheet and tid not in to_sheet:
                raise AuditError(f"adjudication sheet has trace ids that are not in the key: {[tid]!r}")
            real_tid = to_real.get(tid, tid)
            parsed = normalize_label(val)
            if parsed not in (0, 1):
                raise AuditError(f"adjudication for {tid!r} must be 1 or 0, got {val!r}")
            adj_map[real_tid] = int(parsed)

    def convert(parsed):
        if parsed == UNCERTAIN:
            if uncertain_as == "wrong":
                return 0
            if uncertain_as == "correct":
                return 1
            return None
        return parsed

    def definite(raw):
        value = convert(raw)
        return value if value in (0, 1) else None

    rows = []
    unresolved: list[tuple[str, str]] = []
    counts = {
        "agreed": 0,
        "adjudicated": 0,
        "uncertain_number": 0,
        "from_rater_a": 0,
        "from_rater_b": 0,
        "excluded_missing": 0,
        "excluded_disagreement": 0,
        "excluded_uncertain": 0,
    }
    kappa_pairs_a: list[int] = []
    kappa_pairs_b: list[int] = []
    tally = {"a": {1: 0, 0: 0, UNCERTAIN: 0, MISSING: 0}, "b": {1: 0, 0: 0, UNCERTAIN: 0, MISSING: 0}}

    for real_tid, sheet_tid, is_seed in zip(real_ids, sheet_ids, seed_flags):
        if is_seed:
            continue
        raw_a = a_map.get(sheet_tid, MISSING)
        raw_b = b_map.get(sheet_tid, MISSING) if two_raters else MISSING
        tally["a"][raw_a] += 1
        if two_raters:
            tally["b"][raw_b] += 1
        if two_raters and raw_a in (0, 1) and raw_b in (0, 1):
            kappa_pairs_a.append(raw_a)
            kappa_pairs_b.append(raw_b)

        gold = None
        source = None
        if real_tid in adj_map:
            gold = adj_map[real_tid]
            source = "adjudicated"
            counts["adjudicated"] += 1
        elif not two_raters:
            value = definite(raw_a)
            if value is not None:
                gold = value
                if raw_a == UNCERTAIN:
                    source = "uncertain_converted"
                    counts["uncertain_number"] += 1
                else:
                    source = "rater_a"
                    counts["from_rater_a"] += 1
        else:
            va, vb = definite(raw_a), definite(raw_b)
            if va is not None and vb is not None and va == vb:
                gold = va
                if raw_a == UNCERTAIN or raw_b == UNCERTAIN:
                    source = "uncertain_converted"
                    counts["uncertain_number"] += 1
                else:
                    source = "agreed"
                    counts["agreed"] += 1
            elif va is not None and vb is None:
                # The other rater left the item blank, or was uncertain and uncertainty is excluded.
                gold = va
                if raw_a == UNCERTAIN:
                    source = "uncertain_converted"
                    counts["uncertain_number"] += 1
                else:
                    source = "rater_a"
                    counts["from_rater_a"] += 1
            elif vb is not None and va is None:
                gold = vb
                if raw_b == UNCERTAIN:
                    source = "uncertain_converted"
                    counts["uncertain_number"] += 1
                else:
                    source = "rater_b"
                    counts["from_rater_b"] += 1

        if gold is None:
            if raw_a is MISSING and raw_b is MISSING:
                reason = "missing"
            elif UNCERTAIN in (raw_a, raw_b) and (
                raw_a is MISSING or raw_b is MISSING or raw_a == raw_b == UNCERTAIN
            ):
                reason = "uncertain"
            else:
                reason = "disagreement"
            unresolved.append((real_tid, reason))
            counts[f"excluded_{reason}"] += 1
            continue
        row = {"trace_id": real_tid, "gold": int(gold), "source": source}
        if has_look:
            row["look"] = int(look_map[sheet_tid])
        rows.append(row)

    if unresolved and not allow_unresolved:
        preview_parts = []
        for tid, reason in unresolved[:5]:
            sheet_tid = to_sheet[tid]
            if sheet_tid != tid:
                preview_parts.append(f"{sheet_tid} [{tid}] ({reason})")
            else:
                preview_parts.append(f"{tid} ({reason})")
        preview = ", ".join(preview_parts)
        raise AuditError(
            f"{len(unresolved)} of {len(real_ids)} items are unresolved: {preview}. "
            "Resolve them with an adjudication sheet (trace_id, adjudicated_label), "
            "or pass allow_unresolved=True to drop them and report how many were dropped."
        )

    label_columns = ["trace_id", "gold", "source"] + (["look"] if has_look else [])
    labels = pd.DataFrame(rows, columns=label_columns)
    if len(labels):
        labels["gold"] = labels["gold"].astype(int)
        if has_look:
            labels["look"] = labels["look"].astype(int)
    kappa = cohen_kappa(kappa_pairs_a, kappa_pairs_b) if two_raters else None
    agreement = (
        sum(int(x == y) for x, y in zip(kappa_pairs_a, kappa_pairs_b)) / len(kappa_pairs_a)
        if two_raters and kappa_pairs_a
        else None
    )

    def _tally(raw: dict) -> dict:
        out = {}
        for k, v in raw.items():
            name = "missing" if k is MISSING else str(k)
            out[name] = v
        return out

    seed_check = None
    if seed_map:
        a_check = _score_seed_rater(seed_map, a_map, uncertain_as)
        b_check = _score_seed_rater(seed_map, b_map, uncertain_as) if two_raters else None
        seed_warnings = _seed_check_warnings("rater A", a_check, uncertain_as)
        if b_check is not None:
            seed_warnings += _seed_check_warnings("rater B", b_check, uncertain_as)
        seed_wrong = sum(1 for gold in seed_map.values() if gold == 0)
        seed_check = {
            "n_seeds": len(seed_map),
            "n_seeds_wrong": seed_wrong,
            "n_seeds_correct": len(seed_map) - seed_wrong,
            "uncertain_as": uncertain_as,
            "rater_a": a_check,
            "rater_b": b_check,
            "warnings": seed_warnings,
        }

    report = {
        "n_key": len(real_ids),
        "n_seed_key": int(n_seed_key),
        "n_resolved": int(len(labels)),
        "n_excluded": len(unresolved),
        "excluded_ids": [tid for tid, _ in unresolved],
        "excluded_reasons": {
            "missing": counts["excluded_missing"],
            "uncertain": counts["excluded_uncertain"],
            "disagreement": counts["excluded_disagreement"],
        },
        "gold_correct": int((labels["gold"] == 1).sum()) if len(labels) else 0,
        "gold_wrong": int((labels["gold"] == 0).sum()) if len(labels) else 0,
        "sources": {k: v for k, v in counts.items() if not k.startswith("excluded_")},
        "two_raters": two_raters,
        "both_definite": len(kappa_pairs_a) if two_raters else 0,
        "raw_agreement": agreement,
        "cohen_kappa": kappa,
        "rater_a": _tally(tally["a"]),
        "rater_b": _tally(tally["b"]) if two_raters else None,
        "uncertain_as": uncertain_as,
        "allow_unresolved": bool(allow_unresolved),
        "seed_check": seed_check,
    }
    return IngestResult(labels=labels, report=report)


@dataclass
class IngestResult:
    labels: pd.DataFrame
    report: dict


def write_labels(labels: pd.DataFrame, path: str | Path) -> str:
    """Save the resolved labels as CSV (or parquet if the path says so)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".parquet":
        labels.to_parquet(p, index=False)
    else:
        labels.to_csv(p, index=False)
    return str(p)


def validate_labels_frame(df: pd.DataFrame, source: str = "labels") -> pd.DataFrame:
    """Validate and normalize a labels table read from any source."""
    if "trace_id" not in df.columns or "gold" not in df.columns:
        raise AuditError(f"labels file {source!r} must have trace_id and gold columns")
    if len(df) == 0:
        raise AuditError(f"labels file {source!r} has no rows")
    ids = df["trace_id"].astype(str)
    if ids.duplicated().any():
        raise AuditError("labels file repeats trace ids")
    gold = pd.to_numeric(df["gold"], errors="coerce")
    if gold.isna().any() or not gold.isin([0, 1]).all():
        raise AuditError("gold column must contain only 0 (wrong) and 1 (correct)")
    out = pd.DataFrame({"trace_id": ids.to_numpy(), "gold": gold.astype(int).to_numpy()})
    if "source" in df.columns:
        out["source"] = df["source"].astype(str).to_numpy()
    if "look" in df.columns:
        looks = pd.to_numeric(df["look"], errors="coerce")
        valid = looks.notna() & np.isfinite(looks) & (looks == np.floor(looks)) & (looks >= 1)
        if not bool(valid.all()):
            raise AuditError("look column must contain only positive whole numbers")
        out["look"] = looks.astype(int).to_numpy()
    return out


def load_labels(path: str | Path) -> pd.DataFrame:
    """Read a labels file and validate its columns and values."""
    from assay.corpus import read_table

    df = read_table(path)
    return validate_labels_frame(df, repr(str(path)))


def look_digest(labels: pd.DataFrame) -> str:
    """SHA-256 of the (trace_id, look) pairs in sorted order."""
    import hashlib

    if "look" not in labels.columns:
        raise AuditError("labels have no look column")
    pairs = sorted(zip(labels["trace_id"].astype(str), labels["look"].astype(int)))
    h = hashlib.sha256()
    for tid, look in pairs:
        h.update(f"{tid}\t{look}\n".encode())
    return "sha256:" + h.hexdigest()


def labels_digest(labels: pd.DataFrame) -> str:
    """SHA-256 of the (trace_id, gold) pairs in sorted order."""
    import hashlib

    pairs = sorted(zip(labels["trace_id"].astype(str), labels["gold"].astype(int)))
    h = hashlib.sha256()
    for tid, gold in pairs:
        h.update(f"{tid}\t{gold}\n".encode())
    return "sha256:" + h.hexdigest()


def _seed_accuracy_text(check: dict) -> str:
    if check["accuracy"] is None:
        return "n/a"
    lo, hi = check["accuracy_ci95"]
    return f"{pct(check['accuracy'])} ({pct(lo)} to {pct(hi)})"


def _seed_error_text(count: int, total: int, rate, upper) -> str:
    if total == 0:
        return "n/a"
    return f"{count} of {total} ({pct(rate)}; upper 95% {pct(upper)})"


def ingest_report_markdown(report: dict) -> str:
    lines = ["# Audit ingestion report", ""]
    n_seed = report.get("n_seed_key", 0)
    if n_seed:
        lines.append(
            f"- Items in key: {report['n_key']} "
            f"({report['n_key'] - n_seed} audit items, {n_seed} seeded check items)"
        )
    else:
        lines.append(f"- Items in key: {report['n_key']}")
    lines.append(f"- Labels resolved: {report['n_resolved']}")
    lines.append(f"- Items excluded: {report['n_excluded']}")
    if report["n_excluded"]:
        reasons = report["excluded_reasons"]
        lines.append(
            f"  - missing: {reasons['missing']}, uncertain: {reasons['uncertain']}, "
            f"disagreement: {reasons['disagreement']}"
        )
    lines.append(f"- Gold labels: {report['gold_correct']} correct, {report['gold_wrong']} wrong")
    src = report["sources"]
    lines.append(
        f"- Sources: agreed {src['agreed']}, adjudicated {src['adjudicated']}, "
        f"uncertain converted {src['uncertain_number']}, rater A only {src['from_rater_a']}, "
        f"rater B only {src['from_rater_b']}"
    )
    if report["two_raters"]:
        kappa = report["cohen_kappa"]
        agreement = report["raw_agreement"]
        lines.append("")
        lines.append("## Agreement between raters")
        lines.append("")
        lines.append(f"- Items where both raters gave 0 or 1: {report['both_definite']}")
        lines.append(f"- Raw agreement: {'n/a' if agreement is None else f'{agreement:.3f}'}")
        lines.append(f"- Cohen's kappa: {'n/a' if kappa is None else f'{kappa:.3f}'}")
        lines.append("")
        lines.append("A pilot with kappa below roughly 0.6 usually means the instructions or the")
        lines.append("rater pool need work before spending labels on the main audit.")
    seed_check = report.get("seed_check")
    if seed_check:
        lines.append("")
        lines.append("## Seeded rater check")
        lines.append("")
        lines.append(
            f"{seed_check['n_seeds']} planted items with known labels "
            f"({seed_check['n_seeds_correct']} correct, {seed_check['n_seeds_wrong']} wrong) "
            "were mixed into the sheet. They are not part of the resolved labels."
        )
        if seed_check["uncertain_as"] == "exclude":
            lines.append("UNCERTAIN entries on seeded items were left out of scoring.")
        else:
            lines.append(
                f"UNCERTAIN entries on seeded items were scored as {seed_check['uncertain_as']}."
            )
        lines.append("")
        rows = []
        for name, key_name in (("A", "rater_a"), ("B", "rater_b")):
            check = seed_check.get(key_name)
            if check is None:
                continue
            rows.append(
                [
                    name,
                    f"{check['n_scored']} of {check['n_seeds']}",
                    _seed_accuracy_text(check),
                    _seed_error_text(
                        check["misses"],
                        check["wrong_seeds"],
                        check["miss_rate"],
                        check["miss_rate_upper95"],
                    ),
                    _seed_error_text(
                        check["false_alarms"],
                        check["correct_seeds"],
                        check["false_alarm_rate"],
                        check["false_alarm_rate_upper95"],
                    ),
                ]
            )
        lines.append(
            table(
                [
                    "Rater",
                    "Scored",
                    "Accuracy (95% CI)",
                    "Missed wrong seeds",
                    "False alarms on correct seeds",
                ],
                rows,
            )
        )
        lines.append("")
        lines.append(
            "Accuracy intervals are two-sided 95% Clopper-Pearson intervals; miss and "
            "false-alarm limits are one-sided 95% upper limits. This check is advisory: "
            "it does not adjust any certificate for rater error."
        )
        if seed_check["warnings"]:
            lines.append("")
            lines.append("Warnings:")
            for warning in seed_check["warnings"]:
                lines.append(f"- {warning}")
    if report["n_excluded"]:
        lines.append("")
        lines.append("Excluded items were dropped for a reason that can depend on the response")
        lines.append("(disagreement or uncertainty), so a bound computed from the remaining labels")
        lines.append("describes the pool minus those items. Keep exclusions rare.")
    return "\n".join(lines) + "\n"
