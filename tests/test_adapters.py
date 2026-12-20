from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from assay.adapters import convert_openr1, openr1_to_traces
from assay.corpus import CorpusError, build_corpus, read_table


def _raw():
    return pd.DataFrame(
        {
            "uuid": ["u1", "u2"],
            "problem": ["p1", "p2"],
            "answer": ["1", "2"],
            "generations": [["g10", "g11", "g12"], ["g20", "g21"]],
            "correctness_math_verify": [[True, False, False], [False, True]],
            "correctness_llama": [[False, True, False], [False, False]],
        }
    )


def test_openr1_accepts_either_judge():
    traces = openr1_to_traces(_raw())
    assert list(traces.columns) == ["trace_id", "prompt_id", "verdict", "problem", "reference", "response"]
    assert traces["trace_id"].tolist() == ["u1#0", "u1#1", "u1#2", "u2#0", "u2#1"]
    # u1: math verify accepts 0, llama accepts 1, neither accepts 2
    # u2: math verify accepts 1, neither accepts 0
    assert traces["verdict"].tolist() == [True, True, False, False, True]
    assert traces["reference"].tolist() == ["1", "1", "1", "2", "2"]
    assert traces["response"].tolist() == ["g10", "g11", "g12", "g20", "g21"]

    corpus = build_corpus(traces)
    assert corpus.n_prompts == 2 and corpus.n_traces == 5 and corpus.n_accepted == 3
    assert corpus.keys == [(None, 2, 1), (None, 3, 2)]


def test_openr1_handles_numpy_arrays_and_missing_judge():
    raw = _raw()
    raw["generations"] = [np.array(["g10", "g11", "g12"]), np.array(["g20", "g21"])]
    raw["correctness_math_verify"] = [np.array([True, False, False]), np.array([False, True])]
    raw["correctness_llama"] = [np.array([False, True, False]), None]
    traces = openr1_to_traces(raw.drop(columns=[]))
    assert traces["verdict"].tolist() == [True, True, False, False, True]

    no_llama = openr1_to_traces(_raw().drop(columns=["correctness_llama"]))
    assert no_llama["verdict"].tolist() == [True, False, False, False, True]

    # shorter or longer correctness lists than generations are tolerated
    raw = _raw()
    raw["correctness_math_verify"] = [[True], [False, True, True, True]]
    raw["correctness_llama"] = [[False, True], None]
    assert openr1_to_traces(raw)["verdict"].tolist() == [True, True, False, False, True]


def test_openr1_float_nan_and_prompt_ids():
    raw = pd.DataFrame(
        {
            "uuid": ["u1", None, "u1", "  ", float("nan")],
            "problem": ["a", "b", "c", "d", "e"],
            "answer": ["1", "1", "1", "1", "1"],
            "generations": [["g0"], ["g1"], ["g2"], ["g3"], []],
            "correctness_math_verify": [[True], [False], [True], [float("nan")], [True]],
            "correctness_llama": [[None], [None], [None], [True], None],
        }
    )
    traces = openr1_to_traces(raw)
    # row 0 keeps u1; row 1 has no uuid -> row1; row 2 repeats u1 -> row2; row 3 blank uuid -> row3; row 4 has no generations
    assert traces["prompt_id"].tolist() == ["u1", "row1", "row2", "row3"]
    assert traces["trace_id"].tolist() == ["u1#0", "row1#0", "row2#0", "row3#0"]
    assert traces["verdict"].tolist() == [True, False, True, True]


def test_openr1_all_blank_generations_is_an_error():
    raw = _raw()
    raw["generations"] = [None, float("nan")]
    with pytest.raises(CorpusError, match="no traces"):
        openr1_to_traces(raw)

    with pytest.raises(CorpusError, match="correctness_math_verify"):
        openr1_to_traces(_raw().drop(columns=["correctness_math_verify"]))
    with pytest.raises(CorpusError, match="generations"):
        openr1_to_traces(_raw().drop(columns=["generations"]))


def test_as_list_quirks():
    from assay.adapters import _as_list

    assert _as_list(None) == []
    assert _as_list(float("nan")) == []
    assert _as_list([1, 2]) == [1, 2]
    assert _as_list((1, 2)) == [1, 2]
    assert _as_list(np.array([True, False])) == [True, False]
    assert _as_list(np.array(5)) == []
    assert _as_list("abc") == []
    assert _as_list(SimpleNamespace(x=1)) == []


def test_convert_openr1_roundtrip_formats(tmp_path):
    raw = _raw()
    raw["generations"] = [np.array(["g10", "g11", "g12"]), np.array(["g20", "g21"])]
    raw["correctness_math_verify"] = [np.array([True, False, False]), np.array([False, True])]
    raw["correctness_llama"] = [np.array([False, True, False]), np.array([False, False])]
    input_path = tmp_path / "raw.parquet"
    raw.to_parquet(input_path, index=False)
    # reading back gives numpy arrays in the cells; that is the case the adapter must survive
    reloaded = read_table(input_path)
    assert isinstance(reloaded["generations"].iloc[0], np.ndarray)

    for suffix in (".parquet", ".csv", ".jsonl"):
        out = tmp_path / f"traces{suffix}"
        traces = convert_openr1(input_path, out)
        assert len(traces) == 5
        back = read_table(out)
        assert back["trace_id"].tolist() == traces["trace_id"].tolist()
        assert back["verdict"].tolist() == [True, True, False, False, True]

    limited = convert_openr1(input_path, tmp_path / "limited.csv", limit=1)
    assert limited["prompt_id"].tolist() == ["u1", "u1", "u1"]

    with pytest.raises(CorpusError, match="unsupported output format"):
        convert_openr1(input_path, tmp_path / "traces.xlsx")

    empty = tmp_path / "empty.parquet"
    pd.DataFrame(
        {
            "uuid": ["u1"],
            "generations": [[]],
            "correctness_math_verify": [[]],
        }
    ).to_parquet(empty, index=False)
    with pytest.raises(CorpusError, match="no traces"):
        convert_openr1(empty, tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()
