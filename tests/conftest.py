"""Shared fixtures and builders for the test suite."""

from __future__ import annotations

import pandas as pd
import pytest

from assay.corpus import Corpus, build_corpus


def traces_from_prompts(prompts: dict[str, list[bool]], groups: dict[str, str] | None = None) -> pd.DataFrame:
    """Build a trace table from {prompt_id: [verdict, ...]} with text columns."""
    rows = []
    for pid, verdicts in prompts.items():
        for j, verdict in enumerate(verdicts):
            row = {
                "trace_id": f"{pid}#{j}",
                "prompt_id": pid,
                "verdict": bool(verdict),
                "problem": f"problem for {pid}",
                "reference": "42",
                "response": f"response text for {pid} trace {j} " + "x" * 50,
            }
            if groups is not None:
                row["group"] = groups[pid]
            rows.append(row)
    return pd.DataFrame(rows)


def standard_prompts() -> dict[str, list[bool]]:
    """A small corpus with four accepted strata and one rejected-only prompt.

    K=1,S=1: c0, c1        -> 2 accepted traces
    K=2,S=1: b0, b1        -> 2 accepted traces
    K=2,S=2: a0, a1, a2    -> 6 accepted traces
    K=4,S=3: d0            -> 3 accepted traces
    S=0:     e0            -> 0 accepted traces
    """
    return {
        "a0": [True, True],
        "a1": [True, True],
        "a2": [True, True],
        "b0": [True, False],
        "b1": [False, True],
        "c0": [True],
        "c1": [True],
        "d0": [True, True, True, False],
        "e0": [False, False],
    }


@pytest.fixture
def standard_corpus() -> Corpus:
    return build_corpus(traces_from_prompts(standard_prompts()))


def two_strata_prompts(s1_prompts: int, s2_prompts: int) -> dict[str, list[bool]]:
    """K=2 prompts: s1_prompts with S=1 (weight s1_prompts), s2_prompts with S=2 (weight 2*s2_prompts)."""
    prompts: dict[str, list[bool]] = {}
    for i in range(s1_prompts):
        prompts[f"s1_{i:04d}"] = [True, False]
    for i in range(s2_prompts):
        prompts[f"s2_{i:04d}"] = [True, True]
    return prompts


@pytest.fixture
def big_corpus() -> Corpus:
    """K=2,S=1 weight 20 and K=2,S=2 weight 100."""
    return build_corpus(traces_from_prompts(two_strata_prompts(20, 50)))


def labels_for(corpus: Corpus, wrong: dict[tuple, int], seed: int = 0) -> pd.DataFrame:
    """Label every accepted trace in each stratum; `wrong` gives how many are wrong.

    Wrong traces are the first `wrong[key]` accepted traces (sorted by trace id)
    in each stratum, so the result is deterministic.
    """
    acc = corpus.accepted
    if corpus.has_group:
        keys = list(zip(acc["group"], acc["K"].astype(int), acc["S"].astype(int)))
    else:
        keys = [(None, int(k), int(s)) for k, s in zip(acc["K"], acc["S"])]
    frame = acc[["trace_id"]].copy()
    frame["key"] = keys
    frame = frame.sort_values("trace_id")
    rows = []
    for key, part in frame.groupby("key", sort=False):
        n_wrong = int(wrong.get(key, 0))
        ids = part["trace_id"].astype(str).tolist()
        for i, tid in enumerate(ids):
            rows.append({"trace_id": tid, "gold": 0 if i < n_wrong else 1})
    return pd.DataFrame(rows)
