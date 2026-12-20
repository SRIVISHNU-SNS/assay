import numpy as np
import pandas as pd
import pytest

from assay.corpus import (
    CorpusError,
    build_corpus,
    coerce_verdict,
    corpus_digest,
    load_corpus,
    load_traces,
    read_table,
    stratum_dict,
    stratum_from_dict,
    stratum_label,
)
from conftest import standard_prompts, traces_from_prompts


def test_build_corpus_structure(standard_corpus):
    c = standard_corpus
    assert c.n_prompts == 9
    assert c.n_traces == 18
    assert c.n_accepted == 13
    assert c.has_group is False
    assert c.keys == [(None, 1, 1), (None, 2, 1), (None, 2, 2), (None, 4, 3)]
    assert c.strata["n_traces"].tolist() == [2, 2, 6, 3]
    assert c.strata["n_prompts"].tolist() == [2, 2, 3, 1]
    assert c.digest.startswith("sha256:") and len(c.digest) == 71
    acc = c.accepted
    assert set(acc["trace_id"]) == {"c0#0", "c1#0", "b0#0", "b1#1", "a0#0", "a0#1", "a1#0", "a1#1", "a2#0", "a2#1", "d0#0", "d0#1", "d0#2"}
    row = c.traces.set_index("trace_id").loc["e0#0"]
    assert row["K"] == 2 and row["S"] == 0 and not row["accepted"]
    # text columns survive
    assert "problem" in c.traces.columns and "reference" in c.traces.columns and "response" in c.traces.columns


def test_digest_stable_to_order_and_text_but_not_verdict_or_group():
    df = traces_from_prompts(standard_prompts())
    d1 = build_corpus(df).digest
    shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
    assert build_corpus(shuffled).digest == d1
    edited = df.copy()
    edited["problem"] = edited["problem"].str.upper()
    edited["response"] = "different text"
    edited["reference"] = "0"
    assert build_corpus(edited).digest == d1
    flipped = df.copy()
    flipped.loc[flipped["trace_id"] == "e0#0", "verdict"] = True
    assert build_corpus(flipped).digest != d1
    grouped = df.copy()
    grouped["group"] = "g1"
    assert build_corpus(grouped).digest != d1
    renamed = df.copy()
    renamed.loc[renamed["trace_id"] == "a0#0", "trace_id"] = "a0#9"
    assert build_corpus(renamed).digest != d1


def test_coerce_verdict_words_numbers_and_errors():
    values = pd.Series(["yes", "no", 1, 0, True, False, "pass", "failed", 1.0, 0.0, "Y", "N"])
    out = coerce_verdict(values)
    assert out.tolist() == [True, False, True, False, True, False, True, False, True, False, True, False]
    bool_series = pd.Series([True, False])
    assert coerce_verdict(bool_series).tolist() == [True, False]
    for bad in (["maybe"], [2], [1.5], [None], [np.nan]):
        with pytest.raises(CorpusError):
            coerce_verdict(pd.Series(bad))


def test_build_corpus_validation_errors():
    df = traces_from_prompts(standard_prompts())
    with pytest.raises(CorpusError):
        build_corpus(df.drop(columns=["verdict"]))
    with pytest.raises(CorpusError):
        build_corpus(df.drop(columns=["prompt_id"]))
    with pytest.raises(CorpusError):
        build_corpus(df.iloc[0:0])
    with pytest.raises(CorpusError):
        build_corpus(pd.concat([df, df.iloc[[0]]], ignore_index=True))
    with pytest.raises(CorpusError):
        build_corpus(df.assign(trace_id=df["trace_id"].replace("a0#0", "")))
    with pytest.raises(CorpusError):
        build_corpus(df.assign(prompt_id=df["prompt_id"].where(df["trace_id"] != "a0#0")))
    with pytest.raises(CorpusError):
        build_corpus(df.assign(verdict=False))
    mixed_group = df.assign(group="g1")
    mixed_group.loc[mixed_group["trace_id"] == "a0#0", "group"] = "g2"
    with pytest.raises(CorpusError):
        build_corpus(mixed_group)
    with pytest.raises(CorpusError):
        build_corpus(df.assign(verdict="perhaps"))


def test_group_strata_and_missing_group_values():
    prompts = {"a0": [True, True], "a1": [True, False], "b0": [True], "b1": [True, False]}
    groups = {"a0": "math", "a1": "math", "b0": "code", "b1": "code"}
    df = traces_from_prompts(prompts, groups=groups)
    c = build_corpus(df)
    assert c.has_group is True
    assert c.keys == [("code", 1, 1), ("code", 2, 1), ("math", 2, 1), ("math", 2, 2)]
    assert stratum_label(c.keys[0]) == "code|K=1,S=1"
    assert c.strata["n_traces"].tolist() == [1, 1, 1, 2]

    # blank or NaN group cells become an explicit "(missing)" group
    df2 = traces_from_prompts({"a0": [True, True], "b0": [True]})
    df2["group"] = ["math", "math", ""]
    c2 = build_corpus(df2)
    assert c2.has_group is True
    assert c2.keys == [("(missing)", 1, 1), ("math", 2, 2)]

    # a group column that is entirely empty is treated as no grouping
    df3 = traces_from_prompts({"a0": [True, True], "b0": [True]})
    df3["group"] = [None, None, np.nan]
    c3 = build_corpus(df3)
    assert c3.has_group is False
    assert c3.keys == [(None, 1, 1), (None, 2, 2)]


def test_stratum_helpers_roundtrip():
    assert stratum_label((None, 2, 1)) == "K=2,S=1"
    assert stratum_label(("math", 4, 3)) == "math|K=4,S=3"
    key = ("olympiads", 4, 3)
    d = stratum_dict(key)
    assert d == {"group": "olympiads", "K": 4, "S": 3}
    assert stratum_from_dict(d) == key
    assert stratum_dict((None, 2, 1)) == {"K": 2, "S": 1}


def test_load_traces_renames_and_generates_ids(tmp_path):
    df = pd.DataFrame(
        {
            "pid": ["p1", "p1", "p2"],
            "good": ["yes", "no", "yes"],
            "question": ["q1", "q1", "q2"],
            "answer": ["1", "1", "2"],
            "gen": ["a", "b", "c"],
            "topic": ["t1", "t1", "t2"],
        }
    )
    path = tmp_path / "raw.csv"
    df.to_csv(path, index=False)
    traces = load_traces(
        path,
        prompt_col="pid",
        trace_col="does_not_exist",
        verdict_col="good",
        group_col="topic",
        problem_col="question",
        reference_col="answer",
        response_col="gen",
    )
    assert traces["trace_id"].tolist() == ["p1#0", "p1#1", "p2#0"]
    assert traces["prompt_id"].tolist() == ["p1", "p1", "p2"]
    assert traces["verdict"].tolist() == ["yes", "no", "yes"]
    assert traces["group"].tolist() == ["t1", "t1", "t2"]
    assert set(["problem", "reference", "response"]).issubset(traces.columns)
    c = build_corpus(traces)
    assert c.n_prompts == 2 and c.n_accepted == 2

    with pytest.raises(CorpusError):
        load_traces(path, prompt_col="missing", verdict_col="good")
    with pytest.raises(CorpusError):
        load_traces(path, prompt_col="pid", verdict_col="missing")
    with pytest.raises(CorpusError):
        load_traces(path, prompt_col="pid", verdict_col="good", group_col="missing")
    with pytest.raises(CorpusError):
        read_table(tmp_path / "nope.csv")
    with pytest.raises(CorpusError):
        (tmp_path / "data.xyz").write_text("x")
        read_table(tmp_path / "data.xyz")


def test_read_table_and_load_corpus_formats(tmp_path):
    df = pd.DataFrame({"prompt_id": ["p1", "p1"], "trace_id": ["t1", "t2"], "verdict": [1, 0]})
    for name, writer in [
        ("traces.parquet", lambda p: df.to_parquet(p, index=False)),
        ("traces.csv", lambda p: df.to_csv(p, index=False)),
        ("traces.tsv", lambda p: df.to_csv(p, sep="\t", index=False)),
        ("traces.jsonl", lambda p: df.to_json(p, orient="records", lines=True)),
    ]:
        path = tmp_path / name
        writer(path)
        c = load_corpus(path)
        assert c.n_prompts == 1 and c.n_accepted == 1
        assert read_table(path).shape[0] == 2


def test_corpus_digest_handles_missing_group_column(standard_corpus):
    df = standard_corpus.traces[["trace_id", "prompt_id", "verdict", "group"]].copy()
    assert corpus_digest(df) == standard_corpus.digest
