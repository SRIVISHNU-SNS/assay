import numpy as np
import pandas as pd
import pytest

from assay import (
    AuditError,
    certificate_markdown,
    design_audit,
    ingest_labels,
    labels_digest,
    load_labels,
    look_digest,
    run_sequential,
    validate_labels_frame,
    verify_certificate,
    write_design,
    write_labels,
)


def _rater_all_one(sheet_path):
    sheet = pd.read_csv(sheet_path, dtype={"trace_id": str}, keep_default_na=False)
    return pd.DataFrame({"trace_id": sheet["trace_id"], "rater_label": "1"})


def _design_and_key(tmp_path, corpus, n=8, looks=4, seed=3):
    design = design_audit(corpus, n, allocation="equal", seed=seed, looks=looks)
    paths = write_design(design, tmp_path / "design")
    key = pd.read_csv(paths["key"], dtype={"trace_id": str, "blind_id": str})
    return design, paths, key


def _big_sequential_labels(corpus, n=10, wrong_look1=True, wrong_look2=False):
    acc = corpus.accepted.copy()
    acc["S"] = acc["S"].astype(int)
    s1 = sorted(acc.loc[acc["S"] == 1, "trace_id"].astype(str))
    s2 = sorted(acc.loc[acc["S"] == 2, "trace_id"].astype(str))
    rows = []
    for ids in (s1, s2):
        for i, tid in enumerate(ids[:n]):
            gold = 0 if (wrong_look1 and i == 0) else 1
            rows.append({"trace_id": tid, "gold": gold, "look": 1})
        for tid in ids[n : 2 * n]:
            rows.append({"trace_id": tid, "gold": 0 if wrong_look2 else 1, "look": 2})
    return pd.DataFrame(rows)


def test_design_with_looks_blinds_sheet_and_splits_key(standard_corpus, tmp_path):
    plain = design_audit(standard_corpus, 12, allocation="equal", seed=5)
    design = design_audit(standard_corpus, 12, allocation="equal", seed=5, looks=3)
    assert design.meta["looks"] == 3
    assert design.meta["n_sampled"] == plain.meta["n_sampled"]
    assert list(design.sheet.columns) == list(plain.sheet.columns)
    assert "look" not in design.sheet.columns
    assert "look" not in plain.key.columns
    assert list(design.key.columns) == list(plain.key.columns) + ["look"]
    assert design.key["look"].isin([1, 2, 3]).all()
    assert design.key["blind_id"].tolist() == design.sheet["trace_id"].tolist()

    meta_by_stratum = {row["stratum"]: row for row in design.meta["strata"]}
    for stratum, part in design.key.groupby("stratum"):
        counts = [int((part["look"] == k).sum()) for k in (1, 2, 3)]
        assert counts == meta_by_stratum[stratum]["allocated_by_look"]
        assert sum(counts) == len(part)
        assert max(counts) - min(counts) <= 1

    # determinism and fresh randomness per seed
    again = design_audit(standard_corpus, 12, allocation="equal", seed=5, looks=3)
    assert again.key.equals(design.key) and again.sheet.equals(design.sheet)
    other = design_audit(standard_corpus, 12, allocation="equal", seed=6, looks=3)
    assert not other.key["blind_id"].equals(design.key["blind_id"])
    with pytest.raises(AuditError):
        design_audit(standard_corpus, 12, looks=0)
    with pytest.raises(AuditError):
        design_audit(standard_corpus, 12, looks=True)

    paths = write_design(design, tmp_path / "out")
    assert (tmp_path / "out" / "rater.html").exists()
    disk_key = pd.read_csv(paths["key"], dtype={"trace_id": str, "blind_id": str})
    assert "look" in disk_key.columns


def test_design_with_looks_and_seeds_leaves_seed_looks_blank(standard_corpus):
    pool = pd.DataFrame(
        {
            "problem": ["seed problem"],
            "reference": ["42"],
            "response": ["seed response"],
            "gold": [1],
        }
    )
    design = design_audit(standard_corpus, 5, seed=2, seed_items=pool, n_seeds=1, looks=2)
    assert "look" in design.key.columns
    seeds = design.key[design.key["is_seed"] == 1]
    reals = design.key[design.key["is_seed"] == 0]
    assert len(seeds) == 1 and seeds["look"].isna().all()
    assert reals["look"].isin([1, 2]).all()


def test_ingest_carries_look_and_validates_it(standard_corpus, tmp_path):
    design, paths, key = _design_and_key(tmp_path, standard_corpus, n=8, looks=4)
    rater = _rater_all_one(paths["sheet"])
    result = ingest_labels(key, rater)
    assert list(result.labels.columns) == ["trace_id", "gold", "source", "look"]
    got = dict(zip(result.labels["trace_id"], result.labels["look"]))
    expected = {str(t): int(look) for t, look in zip(key["trace_id"], key["look"])}
    assert got == expected

    labels_path = write_labels(result.labels, tmp_path / "labels.csv")
    loaded = load_labels(labels_path)
    assert "look" in loaded.columns
    assert loaded["look"].tolist() == result.labels["look"].tolist()

    bad = key.copy()
    bad.loc[bad.index[0], "look"] = 0
    with pytest.raises(AuditError, match="look"):
        ingest_labels(bad, rater)
    bad = key.copy()
    bad.loc[bad.index[0], "look"] = np.nan
    with pytest.raises(AuditError, match="look"):
        ingest_labels(bad, rater)


def test_labels_frame_look_validation_and_digests(tmp_path):
    frame = pd.DataFrame({"trace_id": ["a", "b"], "gold": [1, 0], "look": [1, 2]})
    out = validate_labels_frame(frame)
    assert out["look"].tolist() == [1, 2]
    with pytest.raises(AuditError, match="look"):
        validate_labels_frame(pd.DataFrame({"trace_id": ["a"], "gold": [1], "look": [0]}))
    with pytest.raises(AuditError, match="look"):
        validate_labels_frame(pd.DataFrame({"trace_id": ["a"], "gold": [1], "look": ["x"]}))
    bad = tmp_path / "bad.csv"
    bad.write_text("trace_id,gold,look\na,1,0\n")
    with pytest.raises(AuditError):
        load_labels(bad)

    swapped = frame.assign(look=[2, 1])
    assert labels_digest(frame) == labels_digest(swapped)
    assert look_digest(frame) != look_digest(swapped)
    with pytest.raises(AuditError):
        look_digest(pd.DataFrame({"trace_id": ["a"], "gold": [1]}))


def test_run_sequential_stops_at_first_certifying_look(big_corpus):
    labels = _big_sequential_labels(big_corpus)
    result = run_sequential(big_corpus, labels, looks=2, budget=0.5, delta=0.1)
    cert = result.certificate
    seq = cert["sequential"]
    assert cert["method"] == "sequential_cp" and cert["certified"] is True
    assert cert["parameters"]["looks"] == 2
    assert cert["parameters"]["alpha_spending"] == "equal"
    assert seq["n_looks"] == 2 and seq["alpha_per_look"] == pytest.approx(0.05)
    assert seq["stopping_look"] == 1 and len(seq["history"]) == 1
    entry = seq["history"][0]
    assert entry["look"] == 1 and entry["new_labels"] == 20 and entry["n_labels"] == 20
    assert entry["n_wrong"] == 2 and entry["stopped"] is True
    assert entry["decision"]["risk_upper_bound"] == pytest.approx(0.4083333, rel=1e-5)
    assert cert["decision"]["risk_upper_bound"] == pytest.approx(0.4083333, rel=1e-5)
    assert cert["decision"]["n_retained"] == 120
    assert cert["audit"]["n_labels"] == 40
    assert cert["audit"]["labels_digest"] == labels_digest(labels)
    assert cert["audit"]["look_digest"] == look_digest(labels)
    assert cert["guarantee"]["confidence"] == pytest.approx(0.9)
    assert "pre-registered" in cert["guarantee"]["statement"]
    assert "stopped at look 1" in cert["guarantee"]["statement"]
    assert result.keep is not None and int(result.keep["keep"].sum()) == 120
    assert any("stopped at look 1" in w for w in cert["warnings"])

    check = verify_certificate(cert, big_corpus, labels, keep=result.keep)
    assert check.ok, check.problems
    assert any("stopped at look 1" in note for note in check.notes)
    md = certificate_markdown(cert)
    assert "## Sequential looks" in md
    assert "stopping look: 1" in md and "certified, stopped" in md

    # Later looks are ignored once an earlier look certifies, even if they are wrong.
    later_wrong = labels.copy()
    later_wrong.loc[later_wrong["look"] == 2, "gold"] = 0
    again = run_sequential(big_corpus, later_wrong, looks=2, budget=0.5, delta=0.1)
    assert again.certificate["sequential"]["stopping_look"] == 1
    assert again.certificate["decision"]["risk_upper_bound"] == pytest.approx(0.4083333, rel=1e-5)


def test_run_sequential_certifies_at_a_later_look(big_corpus):
    labels = _big_sequential_labels(big_corpus)
    result = run_sequential(big_corpus, labels, looks=2, budget=0.2, delta=0.1)
    cert = result.certificate
    seq = cert["sequential"]
    assert cert["certified"] is True
    assert seq["stopping_look"] == 2 and len(seq["history"]) == 2
    assert seq["history"][0]["certified"] is False
    assert seq["history"][0]["stopped"] is False
    assert seq["history"][1]["certified"] is True
    assert seq["history"][1]["n_labels"] == 40 and seq["history"][1]["n_wrong"] == 2
    assert cert["decision"]["risk_upper_bound"] == pytest.approx(0.1916666667, rel=1e-5)
    assert "stopped at look 2" in cert["guarantee"]["statement"]
    assert verify_certificate(cert, big_corpus, labels, keep=result.keep).ok


def test_run_sequential_no_look_certifies(big_corpus):
    labels = _big_sequential_labels(big_corpus)
    result = run_sequential(big_corpus, labels, looks=2, budget=0.0001, delta=0.1)
    cert = result.certificate
    assert cert["method"] == "sequential_cp" and cert["certified"] is False
    assert cert["sequential"]["stopping_look"] is None
    assert len(cert["sequential"]["history"]) == 2
    assert result.keep is None and cert["guarantee"] is None
    assert cert["decision"]["keep_digest"] is None
    assert any("No look certified" in w for w in cert["warnings"])
    check = verify_certificate(cert, big_corpus, labels)
    assert check.ok, check.problems


def test_run_sequential_with_judge_screening(big_corpus):
    labels = _big_sequential_labels(big_corpus)
    judge = pd.DataFrame(
        {"trace_id": big_corpus.accepted["trace_id"].astype(str), "judge_label": "1"}
    )
    result = run_sequential(
        big_corpus, labels, looks=2, budget=0.2, delta=0.1, judge_labels=judge
    )
    cert = result.certificate
    assert "screening" in cert and cert["certified"] is True
    assert cert["sequential"]["stopping_look"] == 2
    statement = cert["guarantee"]["statement"]
    assert "judge labels" in statement and "no assumption is made about the judge" in statement
    check = verify_certificate(cert, big_corpus, labels, keep=result.keep, judge_labels=judge)
    assert check.ok, check.problems


def test_run_sequential_validation_and_tamper_detection(big_corpus):
    labels = _big_sequential_labels(big_corpus)
    with pytest.raises(ValueError, match="look column"):
        run_sequential(big_corpus, labels.drop(columns=["look"]), looks=2, budget=0.2, delta=0.1)
    bad = labels.copy()
    bad.loc[bad.index[0], "look"] = 3
    with pytest.raises(ValueError, match="whole numbers"):
        run_sequential(big_corpus, bad, looks=2, budget=0.2, delta=0.1)
    with pytest.raises(ValueError, match="positive"):
        run_sequential(big_corpus, labels, looks=0, budget=0.2, delta=0.1)
    with pytest.raises(ValueError, match="rule"):
        run_sequential(big_corpus, labels, looks=2, budget=0.2, delta=0.1, rule="bogus")

    clean = _big_sequential_labels(big_corpus, wrong_look1=False)
    result = run_sequential(big_corpus, clean, looks=2, budget=0.5, delta=0.1)
    cert = result.certificate
    # A different look assignment with the same labels and same stratum counts must fail.
    tampered = clean.copy()
    first_look2 = tampered.index[tampered["look"] == 2][0]
    tampered.loc[tampered.index[0], "look"] = 2
    tampered.loc[first_look2, "look"] = 1
    assert labels_digest(tampered) == labels_digest(clean)
    check = verify_certificate(cert, big_corpus, tampered)
    assert not check.ok
    assert any("look" in p.lower() for p in check.problems)

    no_look = verify_certificate(cert, big_corpus, clean.drop(columns=["look"]))
    assert not no_look.ok
    assert any("look column" in p for p in no_look.problems)
