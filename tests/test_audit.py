import json
import re

import numpy as np
import pandas as pd
import pytest

from assay.audit import (
    RATER_INSTRUCTIONS,
    AuditError,
    allocate,
    allocate_capped,
    design_audit,
    ingest_labels,
    ingest_report_markdown,
    labels_digest,
    load_labels,
    normalize_label,
    write_design,
    write_labels,
)
from assay.corpus import build_corpus
from conftest import standard_prompts, traces_from_prompts


def read_sheet(path):
    return pd.read_csv(path, dtype={"trace_id": str}, keep_default_na=False)


def fill_sheet(design_dir, gold_by_trace, name="filled_a.csv", override=None):
    """Simulate a rater: read sheet.csv, look labels up by blind id via the private key."""
    sheet = read_sheet(design_dir / "sheet.csv")
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    lookup = dict(zip(key["blind_id"], key["trace_id"]))
    out = pd.DataFrame({"trace_id": sheet["trace_id"]})
    out["rater_label"] = [gold_by_trace[lookup[b]] for b in sheet["trace_id"]]
    if override:
        out.loc[out["trace_id"].isin(override), "rater_label"] = out.loc[
            out["trace_id"].isin(override), "trace_id"
        ].map(override)
    path = design_dir / name
    out.to_csv(path, index=False)
    return path, out


def test_allocate_equal_proportional_sqrt():
    assert allocate(5, [1, 2, 3], "equal").tolist() == [1, 2, 2]
    assert allocate(2, [1, 2, 3], "equal").tolist() == [0, 1, 1]
    assert allocate(6, [1, 1, 1, 1], "equal").tolist() == [2, 2, 1, 1]
    out = allocate(10, [1, 1, 2], "proportional")
    assert out.tolist() == [3, 2, 5] and out.sum() == 10
    for method in ("proportional", "sqrt"):
        for n in (3, 4, 10, 37):
            a = allocate(n, [100, 1, 1, 500], method)
            assert a.sum() == n
            if n >= 4:
                assert (a >= 1).all()
    assert allocate(0, [1, 2], "proportional").tolist() == [0, 0]
    assert allocate(0, [0, 0], "sqrt").tolist() == [0, 0]
    # equal allocation only uses weights to hand out the remainder
    assert allocate(3, [0, 0], "equal").tolist() == [2, 1]
    with pytest.raises(AuditError):
        allocate(-1, [1, 2])
    with pytest.raises(AuditError):
        allocate(2, [0, 0], "proportional")
    with pytest.raises(AuditError):
        allocate(2, [0, 0], "sqrt")
    with pytest.raises(AuditError):
        allocate(2, [-1, 2])
    with pytest.raises(AuditError):
        allocate(2, [np.nan, 1.0])
    with pytest.raises(AuditError):
        allocate(2, [1, 2], "greedy")


def test_allocate_capped_respects_caps_and_fills():
    a = allocate_capped(6, np.array([10.0, 10.0, 10.0]), np.array([1, 2, 10]), "equal")
    assert a.tolist() == [1, 2, 3]
    assert a.sum() == 6
    a = allocate_capped(20, np.array([5.0, 5.0]), np.array([2, 3]), "proportional")
    assert a.tolist() == [2, 3]
    a = allocate_capped(4, np.array([1.0, 1.0, 100.0]), np.array([0, 2, 100]), "proportional")
    assert a[0] == 0 and a[1] <= 2 and a.sum() == 4


def test_design_blinding_structure_and_files(standard_corpus, tmp_path):
    design = design_audit(standard_corpus, 6, allocation="equal", seed=1)
    assert design.meta["n_sampled"] == 6
    assert design.meta["blinded"] is True
    assert design.allocation_per_stratum == {
        "K=1,S=1": 1,
        "K=2,S=1": 1,
        "K=2,S=2": 2,
        "K=4,S=3": 2,
    }
    sheet, key = design.sheet, design.key
    assert list(sheet.columns) == [
        "trace_id",
        "problem",
        "reference",
        "response_tail",
        "response_file",
        "rater_label",
        "confidence",
        "notes",
    ]
    for forbidden in ("prompt_id", "K", "S", "stratum", "group", "verdict", "accepted"):
        assert forbidden not in sheet.columns
    assert (sheet["rater_label"] == "").all() and (sheet["confidence"] == "").all()
    assert all(re.fullmatch(r"[0-9a-f]{8}", t) for t in sheet["trace_id"])
    assert sheet["trace_id"].is_unique
    assert not set(sheet["trace_id"]) & set(standard_corpus.traces["trace_id"].astype(str))
    assert list(key.columns) == ["trace_id", "blind_id", "prompt_id", "K", "S", "stratum"]
    assert key["blind_id"].tolist() == sheet["trace_id"].tolist()
    assert set(key["trace_id"]).issubset(set(standard_corpus.accepted["trace_id"].astype(str)))
    assert not set(key["prompt_id"]) & {"e0"}
    # blind ids in the sheet map to the stratum the key records
    merged = key.merge(
        standard_corpus.accepted[["trace_id", "K", "S"]].astype({"trace_id": str}),
        on="trace_id",
        suffixes=("_key", ""),
    )
    assert (merged["K_key"] == merged["K"]).all() and (merged["S_key"] == merged["S"]).all()
    assert key["stratum"].tolist() == [f"K={k},S={s}" for k, s in zip(key["K"], key["S"])]
    # responses: one file per sampled row, full text stored, tail truncated
    for row, tid in zip(sheet.itertuples(index=False), key["trace_id"]):
        full = standard_corpus.traces.set_index("trace_id").loc[tid, "response"]
        assert design.responses[row.response_file.split("/")[-1]] == full
        assert row.response_file.startswith("responses/") and row.response_file.endswith(".txt")
        assert len(row.response_tail) <= 3000

    paths = write_design(design, tmp_path / "design")
    assert set(paths) == {"sheet", "key", "design", "responses", "instructions"}
    on_disk_sheet = read_sheet(tmp_path / "design" / "sheet.csv")
    assert on_disk_sheet["trace_id"].tolist() == sheet["trace_id"].tolist()
    on_disk_key = pd.read_csv(tmp_path / "design" / "key.csv", dtype={"trace_id": str, "blind_id": str})
    assert on_disk_key["blind_id"].tolist() == sheet["trace_id"].tolist()
    meta = json.loads((tmp_path / "design" / "design.json").read_text(encoding="utf-8"))
    assert meta["corpus_digest"] == standard_corpus.digest
    assert meta["n_requested"] == 6 and meta["n_sampled"] == 6
    assert [s["available_traces"] for s in meta["strata"]] == [2, 2, 6, 3]
    assert (tmp_path / "design" / "RATER_INSTRUCTIONS.md").read_text(encoding="utf-8") == RATER_INSTRUCTIONS
    for row in on_disk_sheet.itertuples(index=False):
        text = (tmp_path / "design" / row.response_file).read_text(encoding="utf-8")
        assert text == design.responses[row.response_file.split("/")[-1]]


def test_design_is_seeded_and_respects_allocation(standard_corpus):
    d1 = design_audit(standard_corpus, 5, allocation="proportional", seed=7, response_tail_chars=12)
    d2 = design_audit(standard_corpus, 5, allocation="proportional", seed=7, response_tail_chars=12)
    assert d1.key.equals(d2.key)
    assert d1.sheet.equals(d2.sheet)
    assert d1.responses == d2.responses
    d3 = design_audit(standard_corpus, 5, allocation="proportional", seed=8, response_tail_chars=12)
    assert not d3.key["trace_id"].equals(d1.key["trace_id"]) or not d3.key["blind_id"].equals(
        d1.key["blind_id"]
    )
    assert len(d1.sheet["trace_id"].iloc[0]) == 8
    assert all(len(t) <= 12 for t in d1.sheet["response_tail"])
    # deterministic allocation: 5 labels over weights [2,2,6,3], proportional
    raw = 5 * np.array([2, 2, 6, 3]) / 13
    assert d1.key["stratum"].value_counts().to_dict() == {
        "K=2,S=2": 2,
        "K=1,S=1": 1,
        "K=4,S=3": 1,
        "K=2,S=1": 1,
    }
    assert abs(raw.sum() - 5) < 1e-9


def test_design_sampling_covers_every_trace_in_stratum():
    df = traces_from_prompts({"a0": [True, True], "a1": [True, True], "a2": [True, True]})
    corpus = build_corpus(df)
    seen = set()
    for seed in range(120):
        d = design_audit(corpus, 1, seed=seed)
        seen.update(d.key["trace_id"])
        assert d.key["stratum"].tolist() == ["K=2,S=2"]
    assert seen == set(corpus.accepted["trace_id"].astype(str))


def test_design_target_keys_exclusion_and_caps(standard_corpus):
    d = design_audit(standard_corpus, 4, target_keys=[(None, 2, 2)], seed=0)
    assert d.key["stratum"].tolist() == ["K=2,S=2"] * 4
    assert d.key["trace_id"].is_unique
    # sampling more than exists in the target stratum is capped
    d_small = design_audit(standard_corpus, 10, target_keys=[(None, 1, 1)], seed=0)
    assert d_small.meta["n_sampled"] == 2
    assert set(d_small.key["trace_id"]) == {"c0#0", "c1#0"}
    # excluded traces never come back, and the cap shrinks
    d_ex = design_audit(
        standard_corpus,
        10,
        target_keys=[(None, 1, 1)],
        exclude_trace_ids={"c0#0", "a0#0"},
        seed=0,
    )
    assert set(d_ex.key["trace_id"]) == {"c1#0"}
    assert "c0#0" not in set(d_ex.key["trace_id"])
    # empty pool for a target gives a well-formed empty design
    d_empty = design_audit(
        standard_corpus,
        5,
        target_keys=[(None, 1, 1)],
        exclude_trace_ids={"c0#0", "c1#0"},
        seed=0,
    )
    assert d_empty.meta["n_sampled"] == 0
    assert len(d_empty.sheet) == 0 and len(d_empty.key) == 0
    assert "blind_id" in d_empty.key.columns and "stratum" in d_empty.key.columns
    with pytest.raises(AuditError):
        design_audit(standard_corpus, 4, target_keys=[(None, 9, 9)])
    with pytest.raises(AuditError):
        design_audit(standard_corpus, 0)
    with pytest.raises(AuditError):
        design_audit(standard_corpus, 4, response_tail_chars=-1)
    with pytest.raises(AuditError):
        design_audit(standard_corpus, 4, allocation="bogus")


def test_design_without_text_columns_has_minimal_sheet():
    df = traces_from_prompts(standard_prompts())[["trace_id", "prompt_id", "verdict"]]
    corpus = build_corpus(df)
    d = design_audit(corpus, 4, seed=2)
    assert list(d.sheet.columns) == ["trace_id", "rater_label", "confidence", "notes"]
    assert d.responses == {}
    assert set(d.key["stratum"]) == {"K=1,S=1", "K=2,S=1", "K=2,S=2", "K=4,S=3"}


def test_design_with_groups_keeps_group_in_key_only():
    prompts = {"a0": [True, True], "a1": [True, False], "b0": [True]}
    groups = {"a0": "math", "a1": "math", "b0": "code"}
    corpus = build_corpus(traces_from_prompts(prompts, groups=groups))
    d = design_audit(corpus, 3, seed=0)
    assert "group" not in d.sheet.columns
    assert list(d.key.columns) == ["trace_id", "blind_id", "prompt_id", "group", "K", "S", "stratum"]
    assert set(d.key["group"]) == {"math", "code"}
    assert any("|" in s for s in d.key["stratum"])


def test_normalize_label_variants_and_errors():
    for value, expected in [
        (1, 1),
        (0, 0),
        (True, 1),
        (False, 0),
        (1.0, 1),
        (0.0, 0),
        ("1", 1),
        ("0", 0),
        (" correct ", 1),
        ("Wrong", 0),
        ("YES", 1),
        ("no", 0),
        ("pass", 1),
        ("failed", 0),
        ("UNCERTAIN", "uncertain"),
        ("?", "uncertain"),
        ("", None),
        ("  ", None),
        (None, None),
        (np.nan, None),
    ]:
        assert normalize_label(value) == expected
    for bad in (2, -1, 1.5, "maybe", "correct!"):
        with pytest.raises(AuditError):
            normalize_label(bad)


def test_ingest_single_rater_blind_roundtrip(standard_corpus, tmp_path):
    design = design_audit(standard_corpus, 6, allocation="equal", seed=1)
    design_dir = tmp_path / "design"
    write_design(design, design_dir)
    gold_by_trace = {tid: 0 if tid.startswith(("a", "b")) else 1 for tid in design.key["trace_id"]}
    filled_path, filled = fill_sheet(design_dir, gold_by_trace)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    result = ingest_labels(key, pd.read_csv(filled_path))
    labels = result.labels
    assert list(labels.columns) == ["trace_id", "gold", "source"]
    assert labels["trace_id"].tolist() == key["trace_id"].tolist()
    assert labels["gold"].tolist() == [gold_by_trace[t] for t in key["trace_id"]]
    assert (labels["source"] == "rater_a").all()
    assert result.report["n_key"] == 6 and result.report["n_resolved"] == 6
    assert result.report["n_excluded"] == 0
    assert result.report["gold_correct"] + result.report["gold_wrong"] == 6
    n_correct = sum(gold_by_trace[t] for t in key["trace_id"])
    assert result.report["rater_a"] == {
        "1": n_correct,
        "0": 6 - n_correct,
        "uncertain": 0,
        "missing": 0,
    }
    assert result.report["rater_b"] is None
    assert result.report["two_raters"] is False
    assert result.report["cohen_kappa"] is None
    md = ingest_report_markdown(result.report)
    assert "Audit ingestion report" in md and "Items in key: 6" in md
    # the source sheet ids were blind ids, the labels carry real ids
    assert set(labels["trace_id"]) == set(design.key["trace_id"])
    assert not set(labels["trace_id"]) & set(filled["trace_id"])
    # labels digest ignores row order
    assert labels_digest(labels) == labels_digest(labels.sample(frac=1.0, random_state=1))
    flipped = labels.copy()
    flipped.loc[0, "gold"] = 1 - flipped.loc[0, "gold"]
    assert labels_digest(flipped) != labels_digest(labels)


def test_ingest_uncertain_missing_and_results(standard_corpus, tmp_path):
    design = design_audit(standard_corpus, 4, seed=3)
    design_dir = tmp_path / "d"
    write_design(design, design_dir)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    sheet = read_sheet(design_dir / "sheet.csv")
    ids = sheet["trace_id"].tolist()

    # UNCERTAIN with default uncertain_as="wrong" becomes 0
    a = pd.DataFrame({"trace_id": ids, "rater_label": ["UNCERTAIN", "1", "0", "1"]})
    res = ingest_labels(key, a)
    assert res.labels["gold"].tolist() == [0, 1, 0, 1]
    assert res.report["sources"]["uncertain_number"] == 1
    assert res.labels["source"].tolist()[0] == "uncertain_converted"

    # uncertain_as="correct" maps to 1
    res = ingest_labels(key, a, uncertain_as="correct")
    assert res.labels["gold"].tolist() == [1, 1, 0, 1]

    # uncertain_as="exclude" leaves it unresolved unless blank/unresolved allowed
    with pytest.raises(AuditError, match="unresolved"):
        ingest_labels(key, a, uncertain_as="exclude")
    res = ingest_labels(key, a, uncertain_as="exclude", allow_unresolved=True)
    assert len(res.labels) == 3
    assert res.report["excluded_reasons"]["uncertain"] == 1
    assert res.report["n_excluded"] == 1
    assert res.report["excluded_ids"] == [key["trace_id"].iloc[0]]
    assert "Excluded items" in ingest_report_markdown(res.report)

    # blank label is missing
    b = pd.DataFrame({"trace_id": ids[:3] + ["zzz"], "rater_label": ["1", "", "0", "UNCERTAIN"]})
    with pytest.raises(AuditError, match="not in the key"):
        ingest_labels(key, b)
    b = pd.DataFrame({"trace_id": ids[:3], "rater_label": ["1", "", "0"]})
    with pytest.raises(AuditError):
        ingest_labels(key, b)
    res = ingest_labels(key, b, allow_unresolved=True)
    assert len(res.labels) == 2
    assert res.report["excluded_reasons"]["missing"] == 2

    with pytest.raises(AuditError):
        ingest_labels(key, pd.DataFrame({"trace_id": ids, "rater_label": ["1", "0", "0", "2"]}))
    with pytest.raises(AuditError):
        ingest_labels(key, pd.DataFrame({"trace_id": ids + [ids[0]], "rater_label": [1, 0, 0, 1, 1]}))
    with pytest.raises(AuditError):
        ingest_labels(key, pd.DataFrame({"trace_id": ids}))
    with pytest.raises(AuditError):
        ingest_labels(key, pd.DataFrame({"rater_label": [1, 0, 0, 1]}))
    with pytest.raises(AuditError):
        ingest_labels(key, a, uncertain_as="maybe")


def test_ingest_two_raters_agreement_kappa_and_adjudication(standard_corpus, tmp_path):
    design = design_audit(standard_corpus, 6, seed=5)
    design_dir = tmp_path / "d"
    write_design(design, design_dir)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    sheet = read_sheet(design_dir / "sheet.csv")
    ids = sheet["trace_id"].tolist()  # 6 blind ids

    # A: 1 1 0 0 1 0 ; B: 1 0 0 0 1 1 ; disagreements at positions 1 and 5
    a = pd.DataFrame({"trace_id": ids, "rater_label": ["1", "1", "0", "0", "1", "0"]})
    b = pd.DataFrame({"trace_id": ids, "rater_label": ["1", "0", "0", "0", "1", "1"]})
    with pytest.raises(AuditError, match="unresolved"):
        ingest_labels(key, a, b)
    res = ingest_labels(key, a, b, allow_unresolved=True)
    assert len(res.labels) == 4
    assert res.report["n_excluded"] == 2
    assert res.report["excluded_reasons"]["disagreement"] == 2
    assert res.report["sources"]["agreed"] == 4
    assert res.report["both_definite"] == 6
    assert res.report["raw_agreement"] == pytest.approx(4 / 6)
    # both raters use only 1/0 here: kappa from the 6 paired definite labels
    # po = 4/6; pa = 3/6; pb = 3/6; pe = 0.5 -> kappa = (4/6 - 0.5)/0.5 = 1/3
    assert res.report["cohen_kappa"] == pytest.approx(1 / 3)
    assert res.report["rater_a"] == {"1": 3, "0": 3, "uncertain": 0, "missing": 0}
    md = ingest_report_markdown(res.report)
    assert "Cohen's kappa: 0.333" in md

    # adjudication resolves both disagreements; blind ids and real ids both accepted
    adj = pd.DataFrame(
        {
            "trace_id": [ids[1], key["trace_id"].iloc[5]],
            "adjudicated_label": ["0", 1],
        }
    )
    res = ingest_labels(key, a, b, adjudication=adj)
    assert len(res.labels) == 6
    gold = dict(zip(res.labels["trace_id"], res.labels["gold"]))
    assert gold[key["trace_id"].iloc[1]] == 0
    assert gold[key["trace_id"].iloc[5]] == 1
    assert res.report["sources"]["adjudicated"] == 2
    assert res.labels["source"].tolist().count("adjudicated") == 2
    assert res.report["both_definite"] == 6

    with pytest.raises(AuditError):
        ingest_labels(key, a, b, adjudication=pd.DataFrame({"trace_id": [ids[1]], "adjudicated_label": ["UNCERTAIN"]}))
    with pytest.raises(AuditError):
        ingest_labels(key, a, b, adjudication=pd.DataFrame({"trace_id": ["nope"], "adjudicated_label": [1]}))
    with pytest.raises(AuditError):
        ingest_labels(key, a, b, adjudication=pd.DataFrame({"trace_id": [ids[1], ids[1]], "adjudicated_label": [1, 0]}))
    with pytest.raises(AuditError):
        ingest_labels(key, a, b, adjudication=pd.DataFrame({"trace_id": [ids[1]], "label_x": [1]}))


def test_ingest_two_raters_partial_and_uncertain(standard_corpus, tmp_path):
    design = design_audit(standard_corpus, 4, seed=2)
    design_dir = tmp_path / "d"
    write_design(design, design_dir)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    ids = read_sheet(design_dir / "sheet.csv")["trace_id"].tolist()

    # A: 1 UNCERTAIN UNCERTAIN (blank) ; B: 1 0 (blank) 0
    a = pd.DataFrame({"trace_id": ids, "rater_label": ["1", "UNCERTAIN", "", "UNCERTAIN"]})
    b = pd.DataFrame({"trace_id": ids, "rater_label": ["1", "0", "", "0"]})
    # uncertain_as="exclude": pos0 agreed; pos1 A uncertain excluded -> take B=0; pos2 both missing;
    # pos3 A uncertain excluded, B=0 -> take B=0
    res = ingest_labels(key, a, b, uncertain_as="exclude", allow_unresolved=True)
    assert res.report["n_resolved"] == 3
    assert res.report["excluded_reasons"]["missing"] == 1
    by_idx = dict(zip(range(4), [None] * 4))
    out = dict(zip(res.labels["trace_id"], res.labels["gold"]))
    for i in range(4):
        if key["trace_id"].iloc[i] in out:
            by_idx[i] = out[key["trace_id"].iloc[i]]
    assert [by_idx[i] for i in range(4)] == [1, 0, None, 0]
    # kappa only uses both-definite pairs: pos0 (1,1) and pos1? A was UNCERTAIN so excluded; pos3 excluded
    assert res.report["both_definite"] == 1
    assert res.report["cohen_kappa"] is None  # perfect agreement on a single pair is undefined

    # uncertain_as="wrong": pos1 becomes A=0, B=0 -> converted; pos3 A=0, B=0 -> converted
    res = ingest_labels(key, a, b, uncertain_as="wrong", allow_unresolved=True)
    out = dict(zip(res.labels["trace_id"], res.labels["gold"]))
    assert [out.get(key["trace_id"].iloc[i]) for i in range(4)] == [1, 0, None, 0]
    assert res.report["sources"]["uncertain_number"] == 2
    assert res.report["excluded_reasons"]["missing"] == 1


def test_ingest_handwritten_key_without_blind_ids(standard_corpus, tmp_path):
    ids = standard_corpus.accepted["trace_id"].astype(str).tolist()[:3]
    key = pd.DataFrame({"trace_id": ids, "K": [1, 1, 1], "S": [1, 1, 1]})
    a = pd.DataFrame({"trace_id": ids, "label": ["1", "0", "1"]})
    res = ingest_labels(key, a)
    assert res.labels["trace_id"].tolist() == ids
    assert res.labels["gold"].tolist() == [1, 0, 1]
    with pytest.raises(AuditError):
        ingest_labels(pd.DataFrame({"trace_id": [ids[0], ids[0]]}), a)
    with pytest.raises(AuditError):
        ingest_labels(pd.DataFrame({"not_trace": ids}), a)
    blind_key = pd.DataFrame({"trace_id": ids, "blind_id": ["x", "x", "y"]})
    with pytest.raises(AuditError):
        ingest_labels(blind_key, pd.DataFrame({"trace_id": ["x", "y", "z"], "rater_label": [1, 0, 1]}))
    overlap_key = pd.DataFrame({"trace_id": ["x", "y"], "blind_id": ["x", "z"]})
    with pytest.raises(AuditError, match="differ"):
        ingest_labels(overlap_key, pd.DataFrame({"trace_id": ["x", "z"], "rater_label": [1, 0]}))


def test_write_and_load_labels_roundtrip(standard_corpus, tmp_path):
    labels = pd.DataFrame(
        {"trace_id": ["c0#0", "a0#0"], "gold": [1, 0], "source": ["rater_a", "adjudicated"]}
    )
    for name in ("labels.csv", "labels.parquet"):
        path = write_labels(labels, tmp_path / name)
        loaded = load_labels(path)
        assert loaded["trace_id"].tolist() == ["c0#0", "a0#0"]
        assert loaded["gold"].tolist() == [1, 0]
        assert loaded["source"].tolist() == ["rater_a", "adjudicated"]
    bad = tmp_path / "bad.csv"
    bad.write_text("trace_id,gold\nt1,2\n")
    with pytest.raises(AuditError):
        load_labels(bad)
    bad.write_text("trace_id,gold\nt1,1\nt1,0\n")
    with pytest.raises(AuditError):
        load_labels(bad)
    bad.write_text("id,gold\nt1,1\n")
    with pytest.raises(AuditError):
        load_labels(bad)
    bad.write_text("trace_id,gold\n")
    with pytest.raises(AuditError):
        load_labels(bad)
    bad.write_text("trace_id,gold\nt1,x\n")
    with pytest.raises(AuditError):
        load_labels(bad)


def test_rater_instructions_mention_blind_codes_and_labels():
    assert "random codes" in RATER_INSTRUCTIONS
    assert "UNCERTAIN" in RATER_INSTRUCTIONS
    assert "rater_label" in RATER_INSTRUCTIONS
