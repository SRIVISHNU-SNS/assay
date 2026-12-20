import pandas as pd
import pytest

from assay.cli import main
from assay.corpus import CorpusError, build_corpus, detect_columns, load_corpus
from conftest import standard_prompts, traces_from_prompts


def _aliased_traces() -> pd.DataFrame:
    traces = traces_from_prompts(standard_prompts())
    return traces.rename(
        columns={
            "trace_id": "ID",
            "prompt_id": "question_id",
            "verdict": "Correct",
            "problem": "Question",
            "reference": "Answer",
            "response": "Generation",
        }
    )


def test_detect_columns_matches_aliases_case_insensitively():
    found = detect_columns(
        ["ID", "Question_id", "CORRECT", "question", "answer", "generation", "source"]
    )
    assert found == {
        "trace_id": "ID",
        "prompt_id": "Question_id",
        "verdict": "CORRECT",
        "group": "source",
        "problem": "question",
        "reference": "answer",
        "response": "generation",
    }


def test_detect_columns_prefers_first_alias_and_uses_each_column_once():
    found = detect_columns(["id", "trace_id", "prompt", "problem", "answer", "response"])
    assert found["trace_id"] == "trace_id"
    assert found["prompt_id"] == "prompt"
    assert found["problem"] == "problem"
    assert found["reference"] == "answer"
    assert found["response"] == "response"
    assert found["verdict"] is None
    assert found["group"] is None


def test_detect_columns_returns_none_for_unknown_names():
    found = detect_columns(["foo", "bar", "baz"])
    assert set(found.values()) == {None}
    assert set(found) == {
        "trace_id",
        "prompt_id",
        "verdict",
        "group",
        "problem",
        "reference",
        "response",
    }


def test_auto_columns_loads_aliased_table_like_canonical(tmp_path):
    canonical = build_corpus(traces_from_prompts(standard_prompts()))
    path = tmp_path / "aliased.csv"
    _aliased_traces().to_csv(path, index=False)

    # The default stays strict: no named prompt_id or verdict column.
    with pytest.raises(CorpusError):
        load_corpus(path)

    loaded = load_corpus(path, auto_columns=True)
    assert loaded.digest == canonical.digest
    assert loaded.n_prompts == canonical.n_prompts
    assert loaded.n_accepted == canonical.n_accepted
    assert "problem" in loaded.traces.columns and "response" in loaded.traces.columns


def test_auto_columns_picks_up_group_alias(tmp_path):
    traces = traces_from_prompts(standard_prompts()).rename(
        columns={"prompt_id": "uuid", "verdict": "passed", "trace_id": "sample_id"}
    )
    traces["source"] = "demo"
    path = tmp_path / "grouped.csv"
    traces.to_csv(path, index=False)
    corpus = load_corpus(path, auto_columns=True)
    assert corpus.has_group is True
    assert set(corpus.traces["group"]) == {"demo"}


def test_cli_auto_columns_flag(tmp_path, capsys):
    path = tmp_path / "aliased.csv"
    _aliased_traces().to_csv(path, index=False)

    assert main(["report", str(path)]) == 2
    assert "assay: error:" in capsys.readouterr().err

    assert main(["report", str(path), "--auto-columns", "--budget", "0.99"]) == 0
    out = capsys.readouterr().out
    assert "# Assay report" in out and "13 accepted" in out
