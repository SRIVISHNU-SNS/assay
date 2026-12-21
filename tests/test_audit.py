import json
import re
from pathlib import Path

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
from assay.stats import cp_lower, cp_upper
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


def seed_pool_table(n_wrong, n_correct):
    rows = []
    for i in range(n_wrong + n_correct):
        gold = 0 if i < n_wrong else 1
        rows.append(
            {
                "problem": f"seed problem {i}",
                "reference": f"seed ref {i}",
                "response": f"seed response {i}",
                "gold": gold,
            }
        )
    return pd.DataFrame(rows)


def fill_seeded_sheet(design_dir, gold_by_trace, seed_label, name="filled_seeded.csv"):
    """Simulate a rater: real items by lookup, seed items by a callback on (trace_id, gold)."""
    sheet = read_sheet(design_dir / "sheet.csv")
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    by_blind = key.set_index("blind_id")
    labels = []
    for blind in sheet["trace_id"]:
        row = by_blind.loc[blind]
        if int(row["is_seed"]) == 1:
            labels.append(seed_label(row["trace_id"], int(row["seed_gold"])))
        else:
            labels.append(gold_by_trace[row["trace_id"]])
    out = pd.DataFrame({"trace_id": sheet["trace_id"], "rater_label": labels})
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
    assert d_small.meta["warnings"] == [
        "Only 2 of 10 requested labels could be sampled; the target pool was smaller than requested."
    ]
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
    assert d_empty.meta["warnings"] == [
        "No accepted traces were available for the requested target; the design contains 0 sampled labels."
    ]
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
    assert "labeling consistency" in RATER_INSTRUCTIONS


def test_design_with_seeds_is_blinded_and_keeps_audit_sample(standard_corpus, tmp_path):
    pool = seed_pool_table(3, 4)
    plain = design_audit(standard_corpus, 5, seed=11)
    d = design_audit(standard_corpus, 5, seed=11, seed_items=pool, n_seeds=5)
    assert plain.meta["n_seeds"] == 0
    assert "is_seed" not in plain.key.columns and "seed_gold" not in plain.key.columns
    assert d.meta["n_sampled"] == 5
    assert d.meta["n_seeds"] == 5

    sheet, key = d.sheet, d.key
    assert len(sheet) == 10 and len(key) == 10
    assert list(sheet.columns) == list(plain.sheet.columns)
    for forbidden in ("is_seed", "seed_gold", "gold", "stratum", "K", "S"):
        assert forbidden not in sheet.columns
    assert all(re.fullmatch(r"[0-9a-f]{8}", t) for t in sheet["trace_id"])
    assert sheet["trace_id"].is_unique
    assert not set(sheet["trace_id"]) & set(standard_corpus.traces["trace_id"].astype(str))
    assert list(key.columns) == [
        "trace_id",
        "blind_id",
        "prompt_id",
        "K",
        "S",
        "stratum",
        "is_seed",
        "seed_gold",
    ]
    assert key["blind_id"].tolist() == sheet["trace_id"].tolist()

    seed_rows = key[key["is_seed"] == 1]
    real_rows = key[key["is_seed"] == 0]
    assert len(seed_rows) == 5 and len(real_rows) == 5
    # the real audit sample is the same set of traces as without seeds
    assert set(real_rows["trace_id"]) == set(plain.key["trace_id"])
    assert real_rows["seed_gold"].isna().all()
    assert real_rows["K"].notna().all() and real_rows["S"].notna().all()
    assert set(real_rows["stratum"]) <= set(plain.key["stratum"])
    for row in seed_rows.itertuples(index=False):
        assert re.fullmatch(r"seed:\d{5}", row.trace_id)
        idx = int(row.trace_id.split(":")[1])
        assert row.seed_gold == pool.loc[idx, "gold"]
        assert row.prompt_id == row.trace_id
        assert pd.isna(row.K) and pd.isna(row.S)
        assert row.stratum == "seed"
    planting = d.meta["seed_planting"]
    assert planting["pool_size"] == 7 and planting["n_planted"] == 5
    assert planting["n_wrong"] == int((seed_rows["seed_gold"] == 0).sum())
    assert planting["n_correct"] == int((seed_rows["seed_gold"] == 1).sum())

    # the sheet carries seed text under blind ids only; nothing on it says which rows are seeds
    assert sum(p.startswith("seed problem ") for p in sheet["problem"]) == 5
    seed_tids = set(seed_rows["trace_id"])
    corpus_resp = dict(
        zip(standard_corpus.traces["trace_id"].astype(str), standard_corpus.traces["response"])
    )
    assert len(d.responses) == 10
    for row, tid in zip(sheet.itertuples(index=False), key["trace_id"]):
        name = row.response_file.split("/")[-1]
        assert row.response_file == f"responses/{name}" and name == f"{row.trace_id}.txt"
        if tid in seed_tids:
            idx = int(tid.split(":")[1])
            assert row.problem == pool.loc[idx, "problem"]
            assert row.reference == pool.loc[idx, "reference"]
            assert row.response_tail == pool.loc[idx, "response"]
            assert d.responses[name] == pool.loc[idx, "response"]
        else:
            assert d.responses[name] == corpus_resp[tid]

    # deterministic for one seed; another seed changes blind ids and the shuffle
    d2 = design_audit(standard_corpus, 5, seed=11, seed_items=pool, n_seeds=5)
    assert d2.key.equals(d.key) and d2.sheet.equals(d.sheet) and d2.responses == d.responses
    d_other = design_audit(standard_corpus, 5, seed=12, seed_items=pool, n_seeds=5)
    assert not d_other.key["blind_id"].equals(d.key["blind_id"])
    seed_order = [p for p in d.sheet["problem"] if p.startswith("seed problem")]
    other_order = [p for p in d_other.sheet["problem"] if p.startswith("seed problem")]
    assert seed_order != other_order

    paths = write_design(d, tmp_path / "seeded")
    disk_sheet = read_sheet(paths["sheet"])
    assert list(disk_sheet.columns) == list(plain.sheet.columns)
    disk_key = pd.read_csv(paths["key"], dtype={"trace_id": str, "blind_id": str})
    assert list(disk_key.columns) == [
        "trace_id",
        "blind_id",
        "prompt_id",
        "K",
        "S",
        "stratum",
        "is_seed",
        "seed_gold",
    ]
    assert int(disk_key["is_seed"].sum()) == 5
    assert disk_key.loc[disk_key["is_seed"] == 1, "seed_gold"].notna().all()
    assert disk_key.loc[disk_key["is_seed"] == 0, "seed_gold"].isna().all()
    assert disk_key.loc[disk_key["is_seed"] == 1, "K"].isna().all()
    assert disk_key.loc[disk_key["is_seed"] == 1, "blind_id"].isin(disk_sheet["trace_id"]).all()
    meta = json.loads(Path(paths["design"]).read_text(encoding="utf-8"))
    assert meta["n_sampled"] == 5 and meta["n_seeds"] == 5
    assert meta["seed_planting"] == planting


def test_design_seed_defaults_and_validation(standard_corpus):
    pool = seed_pool_table(2, 3)
    d = design_audit(standard_corpus, 4, seed=3, seed_items=pool)
    assert d.meta["n_sampled"] == 4 and d.meta["n_seeds"] == 5
    assert int(d.key["is_seed"].sum()) == 5

    # a seed pool without reference keeps the corpus reference column blank for seeds
    no_ref = pool.drop(columns=["reference"])
    d2 = design_audit(standard_corpus, 4, seed=3, seed_items=no_ref, n_seeds=2)
    assert "reference" in d2.sheet.columns
    seed_blind = d2.key.loc[d2.key["is_seed"] == 1, "blind_id"]
    assert d2.sheet.loc[d2.sheet["trace_id"].isin(seed_blind), "reference"].isna().all()

    # text gold labels are accepted
    worded = pool.assign(gold=["wrong", "wrong", "correct", "correct", "correct"])
    d3 = design_audit(standard_corpus, 4, seed=3, seed_items=worded)
    assert d3.meta["seed_planting"]["n_wrong"] == 2

    # with no real traces left in the target, seeds are still planted
    d4 = design_audit(
        standard_corpus,
        4,
        target_keys=[(None, 1, 1)],
        exclude_trace_ids={"c0#0", "c1#0"},
        seed=0,
        seed_items=pool,
        n_seeds=3,
    )
    assert d4.meta["n_sampled"] == 0 and d4.meta["n_seeds"] == 3
    assert len(d4.sheet) == 3 and len(d4.key) == 3
    assert d4.key["stratum"].tolist() == ["seed"] * 3
    assert d4.key["is_seed"].tolist() == [1, 1, 1]
    assert len(d4.responses) == 3

    bad_cases = [
        (pool.drop(columns=["response"]), None, "missing required columns"),
        (pool.iloc[0:0], None, "no rows"),
        (pool.assign(gold=[0, 1, "UNCERTAIN", 0, 1]), None, "gold"),
        (pool.assign(response=["r", "", "r", "r", "r"]), None, "empty response"),
        (pool.assign(response=[np.nan, "r", "r", "r", "r"]), None, "empty response"),
        (pool.assign(problem=[None, "p", "p", "p", "p"]), None, "empty problem"),
        (pool, 0, "positive"),
        (pool, -2, "positive"),
        (pool, 6, "larger than the seed pool"),
        (pool, 2.5, "whole number"),
    ]
    for items, n_seeds, match in bad_cases:
        with pytest.raises(AuditError, match=match):
            design_audit(standard_corpus, 3, seed_items=items, n_seeds=n_seeds)
    with pytest.raises(AuditError, match="seed_items"):
        design_audit(standard_corpus, 3, n_seeds=2)


def test_ingest_seed_check_perfect_rater(standard_corpus, tmp_path):
    pool = seed_pool_table(5, 35)
    d = design_audit(standard_corpus, 6, seed=4, seed_items=pool)
    design_dir = tmp_path / "d"
    write_design(d, design_dir)
    gold_by_trace = {
        tid: 0 if tid.startswith(("a", "b")) else 1
        for tid in d.key["trace_id"]
        if not str(tid).startswith("seed:")
    }
    filled_path, _ = fill_seeded_sheet(design_dir, gold_by_trace, lambda tid, gold: gold)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    result = ingest_labels(key, pd.read_csv(filled_path))
    labels = result.labels
    assert len(labels) == 6 and not labels["trace_id"].str.startswith("seed:").any()
    assert labels["trace_id"].tolist() == [t for t in key["trace_id"] if not t.startswith("seed:")]
    report = result.report
    assert report["n_key"] == 46 and report["n_seed_key"] == 40 and report["n_resolved"] == 6
    assert report["rater_a"] == {
        "1": int((labels["gold"] == 1).sum()),
        "0": int((labels["gold"] == 0).sum()),
        "uncertain": 0,
        "missing": 0,
    }
    check = report["seed_check"]
    assert check["n_seeds"] == 40
    assert check["n_seeds_wrong"] == 5 and check["n_seeds_correct"] == 35
    assert check["uncertain_as"] == "wrong"
    assert check["rater_b"] is None
    a = check["rater_a"]
    assert a["n_seeds"] == 40 and a["n_scored"] == 40
    assert a["n_uncertain"] == 0 and a["n_missing"] == 0
    assert a["accuracy"] == 1.0
    assert a["accuracy_ci95"] == [cp_lower(40, 40, 0.025), 1.0]
    assert a["accuracy_ci95"][0] >= 0.9
    assert a["misses"] == 0 and a["wrong_seeds"] == 5
    assert a["miss_rate"] == 0.0
    assert a["miss_rate_upper95"] == pytest.approx(cp_upper(0, 5, 0.05))
    assert a["false_alarms"] == 0 and a["correct_seeds"] == 35
    assert a["false_alarm_rate"] == 0.0
    assert a["false_alarm_rate_upper95"] == pytest.approx(cp_upper(0, 35, 0.05))
    assert check["warnings"] == []
    md = ingest_report_markdown(report)
    assert "## Seeded rater check" in md
    assert "Items in key: 46 (6 audit items, 40 seeded check items)" in md
    assert "100.0%" in md
    assert "Warnings:" not in md


def test_ingest_seed_check_sloppy_rater_and_uncertain_modes(standard_corpus, tmp_path):
    pool = seed_pool_table(4, 6)
    d = design_audit(standard_corpus, 6, seed=6, seed_items=pool)
    design_dir = tmp_path / "d"
    write_design(d, design_dir)
    gold_by_trace = {
        tid: 0 if tid.startswith(("a", "b")) else 1
        for tid in d.key["trace_id"]
        if not str(tid).startswith("seed:")
    }

    def sloppy(tid, gold):
        idx = int(tid.split(":")[1])
        calls = {0: 1, 1: 0, 2: "UNCERTAIN", 3: "", 4: 0, 5: "UNCERTAIN"}
        return calls.get(idx, 1)

    filled_path, _ = fill_seeded_sheet(design_dir, gold_by_trace, sloppy)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    filled = pd.read_csv(filled_path, dtype={"trace_id": str}, keep_default_na=False)
    # drop one seed row entirely instead of leaving it blank: missing seeds must not fail ingest
    seed3_blind = key.loc[key["trace_id"] == "seed:00003", "blind_id"].iloc[0]
    rater = filled[filled["trace_id"] != seed3_blind].reset_index(drop=True)

    res = ingest_labels(key, rater)
    assert len(res.labels) == 6 and not res.labels["trace_id"].str.startswith("seed:").any()
    assert res.report["n_key"] == 16 and res.report["n_seed_key"] == 10
    check = res.report["seed_check"]
    assert check["n_seeds"] == 10
    assert check["n_seeds_wrong"] == 4 and check["n_seeds_correct"] == 6
    a = check["rater_a"]
    # idx 0: miss, 1: hit, 2: wrong UNCERTAIN scored as wrong (hit), 3: absent; 4: false alarm,
    # 5: correct UNCERTAIN scored as wrong (false alarm), 6-9: hits
    assert a["n_scored"] == 9 and a["n_uncertain"] == 2 and a["n_missing"] == 1
    assert a["accuracy"] == pytest.approx(6 / 9)
    assert a["accuracy_ci95"] == [cp_lower(6, 9, 0.025), cp_upper(6, 9, 0.025)]
    assert a["misses"] == 1 and a["wrong_seeds"] == 3
    assert a["miss_rate"] == pytest.approx(1 / 3)
    assert a["miss_rate_upper95"] == pytest.approx(cp_upper(1, 3, 0.05))
    assert a["false_alarms"] == 2 and a["correct_seeds"] == 6
    assert a["false_alarm_rate"] == pytest.approx(2 / 6)
    assert a["false_alarm_rate_upper95"] == pytest.approx(cp_upper(2, 6, 0.05))
    warnings = check["warnings"]
    assert any("had no label" in w for w in warnings)
    assert any("only 3 wrong seeded items" in w for w in warnings)
    assert any("starts at" in w and "below 0.90" in w for w in warnings)
    assert not any("correct seeded items" in w for w in warnings)

    # exclude leaves uncertain seeds out of scoring
    res = ingest_labels(key, rater, uncertain_as="exclude")
    a = res.report["seed_check"]["rater_a"]
    assert a["n_scored"] == 7 and a["n_uncertain"] == 2 and a["n_missing"] == 1
    assert a["misses"] == 1 and a["wrong_seeds"] == 2
    assert a["false_alarms"] == 1 and a["correct_seeds"] == 5
    assert a["accuracy"] == pytest.approx(5 / 7)
    assert any("marked UNCERTAIN and left out" in w for w in res.report["seed_check"]["warnings"])

    # correct counts uncertain seeds as correct
    res = ingest_labels(key, rater, uncertain_as="correct")
    a = res.report["seed_check"]["rater_a"]
    assert a["n_scored"] == 9 and a["n_uncertain"] == 2
    assert a["misses"] == 2 and a["wrong_seeds"] == 3
    assert a["false_alarms"] == 1 and a["correct_seeds"] == 6
    assert a["accuracy"] == pytest.approx(6 / 9)

    md = ingest_report_markdown(ingest_labels(key, rater).report)
    assert "## Seeded rater check" in md
    assert "Warnings:" in md and "rater A:" in md


def test_ingest_seed_check_two_raters_and_adjudication(standard_corpus, tmp_path):
    pool = seed_pool_table(2, 3)
    d = design_audit(standard_corpus, 6, seed=5, seed_items=pool)
    design_dir = tmp_path / "d"
    write_design(d, design_dir)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    sheet_ids = key["blind_id"].tolist()
    real_blind = key.loc[key["is_seed"] == 0, "blind_id"].tolist()
    seed_blind = key.loc[key["is_seed"] == 1, "blind_id"].tolist()
    seed_gold = key.loc[key["is_seed"] == 1, "seed_gold"].astype(int).tolist()

    a_labels = {b: 1 for b in real_blind}
    a_labels.update({b: g for b, g in zip(seed_blind, seed_gold)})
    b_labels = {b: 1 for b in real_blind}
    b_labels[real_blind[0]] = 0
    b_labels.update({b: 1 for b in seed_blind})
    rater_a = pd.DataFrame({"trace_id": sheet_ids, "rater_label": [a_labels[b] for b in sheet_ids]})
    rater_b = pd.DataFrame({"trace_id": sheet_ids, "rater_label": [b_labels[b] for b in sheet_ids]})
    adj = pd.DataFrame({"trace_id": [real_blind[0]], "adjudicated_label": [1]})
    res = ingest_labels(key, rater_a, rater_b, adjudication=adj)
    # seeds stay out of the audit agreement statistics and the resolved labels
    assert res.report["both_definite"] == 6
    assert res.report["cohen_kappa"] is not None
    assert len(res.labels) == 6
    check = res.report["seed_check"]
    assert check["n_seeds"] == 5
    assert check["rater_a"]["accuracy"] == 1.0
    b = check["rater_b"]
    assert b["misses"] == 2 and b["wrong_seeds"] == 2
    assert b["miss_rate"] == 1.0 and b["miss_rate_upper95"] == 1.0
    assert b["false_alarms"] == 0 and b["accuracy"] == pytest.approx(3 / 5)
    assert any(w.startswith("rater B:") and "wrong seeded" in w for w in check["warnings"])
    md = ingest_report_markdown(res.report)
    assert "| A |" in md and "| B |" in md


def test_ingest_seed_check_all_uncertain_excluded(standard_corpus, tmp_path):
    pool = seed_pool_table(1, 1)
    d = design_audit(standard_corpus, 3, seed=9, seed_items=pool)
    design_dir = tmp_path / "d"
    write_design(d, design_dir)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    sheet_ids = read_sheet(design_dir / "sheet.csv")["trace_id"].tolist()
    real_blind = set(key.loc[key["is_seed"] == 0, "blind_id"])
    rater = pd.DataFrame(
        {
            "trace_id": sheet_ids,
            "rater_label": ["UNCERTAIN" if b not in real_blind else 1 for b in sheet_ids],
        }
    )
    res = ingest_labels(key, rater, uncertain_as="exclude")
    assert len(res.labels) == 3
    a = res.report["seed_check"]["rater_a"]
    assert a["n_scored"] == 0 and a["n_uncertain"] == 2 and a["n_missing"] == 0
    assert a["accuracy"] is None and a["accuracy_ci95"] is None
    assert a["miss_rate"] is None and a["miss_rate_upper95"] is None
    assert a["false_alarm_rate"] is None and a["false_alarm_rate_upper95"] is None
    warnings = res.report["seed_check"]["warnings"]
    assert any("no seeded items could be scored" in w for w in warnings)
    assert any("UNCERTAIN" in w for w in warnings)
    md = ingest_report_markdown(res.report)
    assert "| A | 0 of 2 | n/a | n/a | n/a |" in md


def test_ingest_seed_key_validation_and_no_seed_reports(standard_corpus, tmp_path):
    plain = design_audit(standard_corpus, 4, seed=2)
    design_dir = tmp_path / "plain"
    write_design(plain, design_dir)
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    ids = read_sheet(design_dir / "sheet.csv")["trace_id"].tolist()
    rater = pd.DataFrame({"trace_id": ids, "rater_label": [1, 0, 1, 1]})
    res = ingest_labels(key, rater)
    assert res.report["n_seed_key"] == 0 and res.report["seed_check"] is None
    md = ingest_report_markdown(res.report)
    assert "Seeded rater check" not in md and "Items in key: 4" in md

    seeded = key.assign(is_seed=[1, 0, 0, 0], seed_gold=[1, None, None, None])
    ok = ingest_labels(seeded, rater)
    assert ok.report["seed_check"]["n_seeds"] == 1
    assert ok.report["seed_check"]["rater_a"]["accuracy"] == 1.0
    with pytest.raises(AuditError, match="seed_gold"):
        ingest_labels(key.assign(is_seed=[1, 0, 0, 0]), rater)
    with pytest.raises(AuditError, match="is_seed"):
        ingest_labels(key.assign(seed_gold=[1, None, None, None]), rater)
    with pytest.raises(AuditError, match="is_seed"):
        ingest_labels(
            key.assign(is_seed=["yes", 0, 0, 0], seed_gold=[1, None, None, None]), rater
        )
    with pytest.raises(AuditError, match="seed_gold"):
        ingest_labels(
            key.assign(is_seed=[1, 0, 0, 0], seed_gold=["UNCERTAIN", None, None, None]), rater
        )
