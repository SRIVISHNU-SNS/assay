import copy
import json

import pandas as pd
import pytest

from assay.audit import labels_digest
from assay.certificate import (
    CERT_SCHEMA,
    certificate_markdown,
    keep_digest,
    keep_frame,
    run_oneshot,
    run_twostage,
    verify_certificate,
    write_certificate,
)
from assay.corpus import build_corpus
from assay.stats import hypergeom_upper
from conftest import labels_for, traces_from_prompts, two_strata_prompts


@pytest.fixture
def fitted(big_corpus):
    """K=2,S=1 weight 20 (2 wrong), K=2,S=2 weight 100 (2 wrong)."""
    wrong = {(None, 2, 1): 2, (None, 2, 2): 2}
    labels = labels_for(big_corpus, wrong)
    labels["source"] = "rater_a"
    return big_corpus, labels


def test_oneshot_certified_structure_and_verify(fitted):
    corpus, labels = fitted
    # every trace is labelled, so the bounds are the observed rates 0.10 and 0.02.
    # The all-strata bound is (20 * 0.10 + 100 * 0.02) / 120 = 0.0333 > 0.03.
    budget = 0.03
    result = run_oneshot(corpus, labels, budget=budget, delta=0.1, rule="threshold")
    cert = result.certificate
    assert cert["schema"] == CERT_SCHEMA
    assert cert["method"] == "oneshot_cp"
    assert cert["certified"] is True
    assert cert["parameters"] == {
        "budget": budget,
        "delta": 0.1,
        "rule": "threshold",
        "simultaneous": "bonferroni",
    }
    assert cert["corpus"]["n_accepted"] == 120 and cert["corpus"]["n_prompts"] == 70
    assert cert["corpus"]["n_traces"] == 140
    assert cert["corpus"]["strata_by"] == ["K", "S"]
    assert cert["audit"] == {"labels_digest": labels_digest(labels), "n_labels": 120}
    assert cert["pilot"] is None
    dec = cert["decision"]
    u1 = hypergeom_upper(2, 20, 20, 0.05)
    u2 = hypergeom_upper(2, 100, 100, 0.05)
    assert u1 == pytest.approx(0.1) and u2 == pytest.approx(0.02)
    assert dec["rule"] == {"type": "threshold", "min_s": 2}
    assert dec["retained_names"] == ["K=2,S=2"]
    assert dec["retained_strata"] == [{"K": 2, "S": 2}]
    assert dec["n_retained"] == 100
    assert dec["fraction_retained"] == pytest.approx(100 / 120)
    assert dec["risk_upper_bound"] == pytest.approx(u2)
    assert dec["estimated_risk"] == pytest.approx(2.5 / 101)
    assert dec["keep_digest"] == result.certificate["decision"]["keep_digest"]
    assert dec["keep_digest"].startswith("sha256:")
    s1, s2 = cert["strata"]
    assert s1["stratum"] == "K=2,S=1" and s1["n_audited"] == 20 and s1["n_wrong"] == 2
    assert s1["upper_bound"] == pytest.approx(u1) and s1["alpha"] == pytest.approx(0.05)
    assert s2["weight"] == 100 and s2["n_prompts"] == 50
    assert s1["wrong_rate"] == pytest.approx(0.1)
    g = cert["guarantee"]
    assert g["confidence"] == pytest.approx(0.9)
    assert g["budget"] == budget and g["risk_bound"] == pytest.approx(u2)
    assert "With probability at least 0.90" in g["statement"]
    assert cert["warnings"] == []

    # keep frame: one row per accepted trace, keep=1 only for K=2,S=2
    keep = result.keep
    assert list(keep.columns) == ["trace_id", "keep"]
    assert len(keep) == 120 and int(keep["keep"].sum()) == 100
    acc = corpus.accepted
    s2_ids = set(acc.loc[acc["S"] == 2, "trace_id"].astype(str))
    assert set(keep.loc[keep["keep"] == 1, "trace_id"]) == s2_ids
    assert keep["trace_id"].tolist() == sorted(keep["trace_id"])
    assert dec["keep_digest"] == keep_digest(s2_ids)

    v = verify_certificate(cert, corpus, labels, keep=keep)
    assert v.ok, v.problems
    assert v.problems == []
    # freshly generated timestamps/warnings are tolerated
    cert2 = copy.deepcopy(cert)
    cert2["created_at"] = "2001-01-01T00:00:00+00:00"
    cert2["warnings"] = ["note added by a reader"]
    cert2["assay_version"] = "9.9.9"
    v = verify_certificate(cert2, corpus, labels)
    assert v.ok, v.problems
    assert any("9.9.9" in n for n in v.notes)


def test_oneshot_errors_on_bad_inputs(fitted):
    corpus, labels = fitted
    with pytest.raises(ValueError):
        run_oneshot(corpus, labels, budget=0.0, delta=0.1)
    with pytest.raises(ValueError):
        run_oneshot(corpus, labels, budget=0.03, delta=1.0)
    with pytest.raises(ValueError):
        run_oneshot(corpus, labels, budget=0.03, delta=0.1, rule="bogus")
    with pytest.raises(ValueError):
        run_oneshot(corpus, labels, budget=0.03, delta=0.1, method="magic")
    with pytest.raises(ValueError):
        run_oneshot(corpus, labels, budget=0.03, delta=0.1, simultaneous="holm")
    with pytest.raises(ValueError):
        run_oneshot(corpus, labels.assign(trace_id="ghost"), budget=0.03, delta=0.1)


def test_oneshot_not_certified_has_no_selection(fitted, tmp_path):
    corpus, labels = fitted
    result = run_oneshot(corpus, labels, budget=0.01, delta=0.1)
    cert = result.certificate
    assert cert["certified"] is False
    assert result.keep is None
    dec = cert["decision"]
    assert dec["rule"] is None and dec["retained_strata"] == [] and dec["retained_names"] == []
    assert dec["n_retained"] == 0 and dec["fraction_retained"] == 0.0
    assert dec["estimated_risk"] is None and dec["risk_upper_bound"] is None
    assert dec["keep_digest"] is None
    assert cert["guarantee"] is None
    assert any("No candidate rule met the budget" in w for w in cert["warnings"])
    v = verify_certificate(cert, corpus, labels)
    assert v.ok, v.problems
    assert any("Not certified" in n for n in v.notes)
    keep = pd.DataFrame({"trace_id": corpus.accepted["trace_id"].astype(str), "keep": 0})
    v = verify_certificate(cert, corpus, labels, keep=keep)
    assert not v.ok and any("no retained selection" in p for p in v.problems)
    # stale keep.csv is removed when the new result has no selection
    out = tmp_path / "cert"
    write_certificate(cert, out, result.keep)
    assert not (out / "keep.csv").exists()
    (out / "keep.csv").write_text("stale")
    write_certificate(cert, out, None)
    assert not (out / "keep.csv").exists()


def test_oneshot_plugin_method(fitted, tmp_path):
    corpus, labels = fitted
    result = run_oneshot(corpus, labels, budget=0.08, delta=0.1, method="plugin")
    cert = result.certificate
    assert cert["method"] == "plugin"
    assert cert["certified"] is None
    assert cert["guarantee"] is None
    assert cert["parameters"]["simultaneous"] is None
    dec = cert["decision"]
    # plugin estimates: S=1 jeffreys(2,20)=2.5/21=0.119; S=2 jeffreys(2,100)=0.02475
    # all: (20*.119+100*.02475)/120 = 0.0404 <= 0.08 -> keeps everything
    assert dec["rule"] == {"type": "threshold", "min_s": 1}
    assert dec["n_retained"] == 120
    assert dec["risk_upper_bound"] is None
    assert dec["estimated_risk"] == pytest.approx((20 * 2.5 / 21 + 100 * 2.5 / 101) / 120)
    assert all("upper_bound" not in s for s in cert["strata"])
    assert any("Plugin selection uses point estimates" in w for w in cert["warnings"])
    assert result.keep is not None and int(result.keep["keep"].sum()) == 120
    write_certificate(cert, tmp_path / "plugin", result.keep)
    assert (tmp_path / "plugin" / "keep.csv").exists()
    v = verify_certificate(cert, corpus, labels, keep=result.keep)
    assert v.ok, v.problems
    assert any("Method is plugin" in n for n in v.notes)

    # plugin with nothing feasible
    none = run_oneshot(corpus, labels, budget=0.01, delta=0.1, method="plugin")
    assert none.keep is None and none.certificate["decision"]["rule"] is None
    assert verify_certificate(none.certificate, corpus, labels).ok


def test_oneshot_ranked_and_sidak(fitted):
    corpus, labels = fitted
    r = run_oneshot(corpus, labels, budget=0.03, delta=0.1, rule="ranked")
    dec = r.certificate["decision"]
    assert dec["rule"]["type"] == "ranked"
    assert dec["retained_names"] == ["K=2,S=2"]
    assert dec["risk_upper_bound"] == pytest.approx(hypergeom_upper(2, 100, 100, 0.05))
    v = verify_certificate(r.certificate, corpus, labels, keep=r.keep)
    assert v.ok, v.problems

    s = run_oneshot(corpus, labels, budget=0.03, delta=0.1, simultaneous="sidak")
    alpha = 1 - 0.9 ** 0.5
    assert s.certificate["strata"][0]["alpha"] == pytest.approx(alpha)
    assert s.certificate["decision"]["risk_upper_bound"] == pytest.approx(
        hypergeom_upper(2, 100, 100, alpha)
    )


def test_oneshot_partial_labels_and_warnings(standard_corpus):
    # label every S=2 trace (6 traces, all correct); S=1 and K=4,S=3 stay unaudited.
    # Weights: K=1,S=1: 2, K=2,S=1: 2, K=2,S=2: 6, K=4,S=3: 3.
    labels = pd.DataFrame(
        {
            "trace_id": standard_corpus.accepted.loc[standard_corpus.accepted["S"] == 2, "trace_id"].astype(str),
            "gold": 1,
        }
    )
    # A fully audited clean stratum has upper bound exactly 0.0, so S>=2 gets
    # (6 * 0 + 3 * 1) / 9 = 0.333 from the unaudited K=4,S=3 stratum alone.
    r = run_oneshot(standard_corpus, labels, budget=0.3, delta=0.1)
    cert = r.certificate
    assert cert["certified"] is False
    assert any("received no audit labels" in w for w in cert["warnings"])
    # At budget 0.4, threshold rule S>=2 is feasible: (6 * 0 + 3) / 9 = 0.333.
    r2 = run_oneshot(standard_corpus, labels, budget=0.4, delta=0.1)
    assert r2.certificate["certified"] is True
    assert r2.certificate["decision"]["retained_names"] == ["K=2,S=2", "K=4,S=3"]
    assert r2.certificate["decision"]["risk_upper_bound"] == pytest.approx(3 / 9)
    v = verify_certificate(r2.certificate, standard_corpus, labels, keep=r2.keep)
    assert v.ok, v.problems
    # Ranked orders by upper bound: K=2,S=2 (0.0), then the three unaudited
    # strata (1.0) in canonical order: K=1,S=1, K=2,S=1, K=4,S=3.
    # At budget 0.45 the largest prefix within budget is the first three,
    # (0 + 2 + 2) / 10 = 0.40; adding K=4,S=3 gives 7 / 13 = 0.538 > 0.45.
    r3 = run_oneshot(standard_corpus, labels, budget=0.45, delta=0.1, rule="ranked")
    assert r3.certificate["certified"] is True
    assert set(r3.certificate["decision"]["retained_names"]) == {"K=1,S=1", "K=2,S=1", "K=2,S=2"}
    assert r3.certificate["decision"]["risk_upper_bound"] == pytest.approx(0.4)
    v = verify_certificate(r3.certificate, standard_corpus, labels, keep=r3.keep)
    assert v.ok, v.problems


def test_verification_detects_tampering(fitted):
    corpus, labels = fitted
    result = run_oneshot(corpus, labels, budget=0.03, delta=0.1)
    cert = result.certificate
    keep = result.keep

    def bad(mutator, *, use_labels=None, use_keep=keep, use_corpus=None, pilot=None):
        c = copy.deepcopy(cert)
        mutator(c)
        return verify_certificate(c, use_corpus or corpus, use_labels or labels, pilot_labels=pilot, keep=use_keep)

    assert not bad(lambda c: c["decision"].__setitem__("risk_upper_bound", 0.01)).ok
    assert not bad(lambda c: c["decision"].__setitem__("n_retained", 99)).ok
    assert not bad(lambda c: c["decision"].__setitem__("keep_digest", "sha256:" + "0" * 64)).ok
    assert not bad(lambda c: c["guarantee"].__setitem__("statement", "trust me")).ok
    assert not bad(lambda c: c.__setitem__("certified", False)).ok
    assert not bad(lambda c: c["strata"][0].__setitem__("n_wrong", 1)).ok
    assert not bad(lambda c: c.__setitem__("extra", 1)).ok
    assert not bad(lambda c: c.__setitem__("schema", "other/v9")).ok
    assert not bad(lambda c: c["decision"].__setitem__("retained_names", ["K=2,S=1"])).ok
    assert not bad(lambda c: c["parameters"].__setitem__("delta", 0.5)).ok
    assert not bad(lambda c: c.__setitem__("method", "nonsense")).ok
    assert not bad(lambda c: c.pop("decision")).ok

    # different labels
    other = labels.copy()
    other.loc[other.index[0], "gold"] = 1 - other.loc[other.index[0], "gold"]
    v = verify_certificate(cert, corpus, other)
    assert not v.ok and any("labels" in p for p in v.problems)
    # missing labels
    v = verify_certificate(cert, corpus, None)
    assert not v.ok and any("labels" in p for p in v.problems)
    # different corpus (flip a rejected verdict so strata change)
    traces = corpus.traces.copy()
    traces.loc[traces["verdict"] == False, "verdict"] = True  # noqa: E712
    other_corpus = build_corpus(traces)
    v = verify_certificate(cert, other_corpus, labels)
    assert not v.ok
    # keep tampering
    k2 = keep.copy()
    i = k2.index[k2["keep"] == 1][0]
    k2.loc[i, "keep"] = 0
    v = verify_certificate(cert, corpus, labels, keep=k2)
    assert not v.ok and any(p.startswith("keep:") for p in v.problems)
    k3 = keep.iloc[:-1]
    v = verify_certificate(cert, corpus, labels, keep=k3)
    assert not v.ok
    v = verify_certificate(cert, corpus, labels, keep=keep.rename(columns={"keep": "kept"}))
    assert not v.ok
    # non-dict certificate
    assert not verify_certificate([], corpus, labels).ok


def test_certificate_markdown_sections(fitted):
    corpus, labels = fitted
    cert = run_oneshot(corpus, labels, budget=0.03, delta=0.1).certificate
    md = certificate_markdown(cert)
    assert md.startswith("# Assay certificate")
    assert "## What this certifies" in md
    assert "## Decision rule: keep strata with S >= 2" in md
    assert "Retained strata: `K=2,S=2`" in md
    assert "Upper bound on the wrong rate of the retained pool" in md
    assert "| K=2,S=2 | 100 | 100 | 2 | 2.00% |" in md
    cert_none = run_oneshot(corpus, labels, budget=0.01, delta=0.1).certificate
    md_none = certificate_markdown(cert_none)
    assert md_none.startswith("# Assay result: not certified")
    assert "no candidate" in md_none.lower() or "Nothing is retained" in md_none
    assert "Estimated wrong rate in the retained pool: n/a" in md_none
    md_plugin = certificate_markdown(
        run_oneshot(corpus, labels, budget=0.08, delta=0.1, method="plugin").certificate
    )
    assert md_plugin.startswith("# Assay selection (no risk guarantee)")
    assert "Upper bound on the wrong rate" not in md_plugin


# ---------------------------------------------------------------- two stage


def make_twostage_corpus():
    """K=2,S=1 weight 30 with 6 wrong; K=2,S=2 weight 300 with 6 wrong."""
    corpus = build_corpus(traces_from_prompts(two_strata_prompts(30, 150)))
    return corpus


def two_stage_labels(corpus):
    """Pilot: 30 S=1 labels (6 wrong) and 50 S=2 labels (1 wrong), from a fixed seed.

    Cert: 200 fresh labels from the remaining S=2 traces, containing 4 wrong.
    """
    acc = corpus.accepted.copy()
    acc["trace_id"] = acc["trace_id"].astype(str)
    s1 = acc.loc[acc["S"] == 1].sort_values("trace_id")["trace_id"].tolist()
    s2 = acc.loc[acc["S"] == 2].sort_values("trace_id")["trace_id"].tolist()
    pilot_s1 = s1[:30]  # all of S=1
    pilot_s2 = s2[:50]
    pilot = pd.DataFrame(
        {
            "trace_id": pilot_s1 + pilot_s2,
            "gold": [0] * 6 + [1] * 24 + [0] + [1] * 49,
        }
    )
    remaining = s2[50:]
    cert_ids = remaining[:200]
    cert = pd.DataFrame({"trace_id": cert_ids, "gold": [0] * 4 + [1] * 196})
    return pilot, cert


def test_twostage_certified_structure_and_verify(fitted):
    corpus = make_twostage_corpus()
    pilot, cert_labels = two_stage_labels(corpus)
    result = run_twostage(corpus, pilot, cert_labels, budget=0.04, delta=0.1, rule="threshold")
    cert = result.certificate
    assert cert["method"] == "twostage_cp"
    assert cert["certified"] is True
    assert cert["parameters"] == {
        "budget": 0.04,
        "delta": 0.1,
        "rule": "threshold",
        "simultaneous": "bonferroni_over_retained_strata",
    }
    assert cert["audit"] == {"labels_digest": labels_digest(cert_labels), "n_labels": 200}
    pilot_block = cert["pilot"]
    assert pilot_block["n_labels"] == 80 and pilot_block["n_pilot_wrong"] == 7
    assert pilot_block["rule"] == {"type": "threshold", "min_s": 2}
    assert pilot_block["labels_digest"] == labels_digest(pilot)
    # pilot plugin estimates: S=1 jeffreys(6,30)=6.5/31=0.2097; S=2 jeffreys(1,50)=1.5/51=0.02941
    # all: (30*.2097+300*.02941)/330 = 0.0458 > 0.04 ; S>=2: 0.02941 <= 0.04
    assert pilot_block["estimated_risk"] == pytest.approx(1.5 / 51)
    dec = cert["decision"]
    assert dec["rule"] == {"type": "threshold", "min_s": 2}
    assert dec["retained_names"] == ["K=2,S=2"]
    assert dec["n_retained"] == 300
    assert dec["fraction_retained"] == pytest.approx(300 / 330)
    u2 = hypergeom_upper(4, 200, 250, 0.1)
    assert u2 == pytest.approx(0.028)  # 7 of the remaining 250 traces allowed wrong
    expected_bound = (1 + (300 - 50) * u2) / 300
    assert expected_bound == pytest.approx(0.0266667, abs=1e-6)
    assert dec["risk_upper_bound"] == pytest.approx(expected_bound)
    assert expected_bound <= 0.04
    # combined estimate for S=2: pilot 1 wrong + cert 4 wrong of 250 labels
    assert dec["estimated_risk"] == pytest.approx((1 + 4 + 0.5) / (50 + 200 + 1))
    assert dec["keep_digest"].startswith("sha256:")
    assert cert["guarantee"]["risk_bound"] == pytest.approx(expected_bound)
    assert "pilot audit" in cert["guarantee"]["statement"]

    s1, s2 = cert["strata"]
    assert s1["in_pilot_rule"] is False and s1["pilot_n_audited"] == 30 and s1["pilot_n_wrong"] == 6
    assert s2["in_pilot_rule"] is True and s2["pilot_n_audited"] == 50 and s2["pilot_n_wrong"] == 1
    assert s2["n_audited"] == 200 and s2["n_wrong"] == 4
    assert s2["upper_bound"] == pytest.approx(expected_bound)
    assert s2["alpha"] == pytest.approx(0.1)

    keep = result.keep
    assert len(keep) == 330 and int(keep["keep"].sum()) == 300
    s2_ids = set(corpus.accepted.loc[corpus.accepted["S"] == 2, "trace_id"].astype(str))
    assert set(keep.loc[keep["keep"] == 1, "trace_id"]) == s2_ids

    v = verify_certificate(cert, corpus, cert_labels, pilot_labels=pilot, keep=keep)
    assert v.ok, v.problems
    # pilot labels are required
    v = verify_certificate(cert, corpus, cert_labels)
    assert not v.ok and any("pilot_labels" in p for p in v.problems)
    # swapped labels fail the digests
    v = verify_certificate(cert, corpus, pilot, pilot_labels=cert_labels)
    assert not v.ok
    v = verify_certificate(cert, corpus, cert_labels, pilot_labels=pilot.iloc[:-1])
    assert not v.ok and any("pilot_labels" in p for p in v.problems)
    # tampering
    c2 = copy.deepcopy(cert)
    c2["decision"]["risk_upper_bound"] = expected_bound - 0.001
    assert not verify_certificate(c2, corpus, cert_labels, pilot_labels=pilot, keep=keep).ok
    c3 = copy.deepcopy(cert)
    c3["pilot"]["n_pilot_wrong"] = 6
    assert not verify_certificate(c3, corpus, cert_labels, pilot_labels=pilot, keep=keep).ok
    md = certificate_markdown(cert)
    assert "## Pilot audit" in md and "Pilot rule: keep strata with S >= 2" in md
    assert "## Decision rule: keep strata with S >= 2" in md
    assert "| K=2,S=2 | 300 | 50 | 1 | 200 | 4 |" in md or "| K=2,S=2 | 300 | 50 | 1 | 200 | 4 |" in md


def test_twostage_rejects_overlap_and_bad_params(fitted):
    corpus = make_twostage_corpus()
    pilot, cert_labels = two_stage_labels(corpus)
    overlap = pd.concat([cert_labels.iloc[:5], pilot.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="share 1 trace ids"):
        run_twostage(corpus, pilot, overlap, budget=0.04, delta=0.1)
    with pytest.raises(ValueError):
        run_twostage(corpus, pilot, cert_labels, budget=0.0, delta=0.1)
    with pytest.raises(ValueError):
        run_twostage(corpus, pilot, cert_labels, budget=0.04, delta=1.0)
    with pytest.raises(ValueError):
        run_twostage(corpus, pilot, cert_labels, budget=0.04, delta=0.1, rule="bogus")


def test_twostage_pilot_retains_nothing(fitted):
    corpus = make_twostage_corpus()
    pilot, cert_labels = two_stage_labels(corpus)
    pilot_high = pilot.copy()
    pilot_high["gold"] = 0  # every pilot trace looks wrong -> plugin estimate ~0.9 everywhere
    result = run_twostage(corpus, pilot_high, cert_labels, budget=0.05, delta=0.1)
    cert = result.certificate
    assert cert["certified"] is False
    assert result.keep is None
    assert cert["pilot"]["rule"] is None and cert["pilot"]["estimated_risk"] is None
    assert cert["pilot"]["n_labels"] == 80
    dec = cert["decision"]
    assert dec["rule"] is None and dec["risk_upper_bound"] is None and dec["keep_digest"] is None
    assert cert["guarantee"] is None
    assert any("retained nothing" in w for w in cert["warnings"])
    # outside labels are ignored and reported
    assert any("outside the pilot rule" in w for w in cert["warnings"])
    assert all(s["in_pilot_rule"] is False for s in cert["strata"])
    v = verify_certificate(cert, corpus, cert_labels, pilot_labels=pilot_high)
    assert v.ok, v.problems
    assert any("no candidate rule" in n for n in v.notes)
    keep = keep_frame(corpus, [])
    v = verify_certificate(cert, corpus, cert_labels, pilot_labels=pilot_high, keep=keep)
    assert not v.ok and any("no retained selection" in p for p in v.problems)


def test_twostage_pilot_rule_fails_certification(fitted):
    corpus = make_twostage_corpus()
    pilot, cert_labels = two_stage_labels(corpus)
    # make most certification labels wrong so the bound is far above budget
    bad_cert = cert_labels.copy()
    bad_cert["gold"] = 0
    result = run_twostage(corpus, pilot, bad_cert, budget=0.04, delta=0.1)
    cert = result.certificate
    assert cert["certified"] is False
    assert result.keep is None
    dec = cert["decision"]
    assert dec["rule"] == {"type": "threshold", "min_s": 2}
    assert dec["retained_names"] == ["K=2,S=2"]
    assert dec["risk_upper_bound"] is not None and dec["risk_upper_bound"] > 0.04
    assert dec["keep_digest"] is None
    assert cert["guarantee"] is None
    assert any("could not be certified" in w for w in cert["warnings"])
    v = verify_certificate(cert, corpus, bad_cert, pilot_labels=pilot)
    assert v.ok, v.problems
    assert any("Not certified" in n for n in v.notes)
    keep = keep_frame(corpus, [(None, 2, 2)])
    v = verify_certificate(cert, corpus, bad_cert, pilot_labels=pilot, keep=keep)
    assert not v.ok and any("no retained selection" in p for p in v.problems)
    md = certificate_markdown(cert)
    assert md.startswith("# Assay result: not certified")
    assert "not certified" in md and "proposed pool" in md


def test_twostage_without_cert_labels_in_retained_stratum(fitted):
    corpus = make_twostage_corpus()
    pilot, cert_labels = two_stage_labels(corpus)
    # overwrite pilot so it keeps both strata (label everything correct)
    pilot_all_clean = pilot.copy()
    pilot_all_clean["gold"] = 1
    result = run_twostage(corpus, pilot_all_clean, cert_labels, budget=0.1, delta=0.1)
    cert = result.certificate
    assert cert["pilot"]["rule"] == {"type": "threshold", "min_s": 1}
    dec = cert["decision"]
    assert set(dec["retained_names"]) == {"K=2,S=1", "K=2,S=2"}
    # S=1 has no certification labels: its bound is (x_p + (W - n_p) * 1) / W = (0 + 0)/30 = 0
    # because the pilot labelled every S=1 trace (n_p = W = 30). S=2 has cert labels.
    s1, s2 = cert["strata"]
    assert s1["upper_bound"] == pytest.approx(0.0)
    assert s2["upper_bound"] == pytest.approx((0 + (300 - 50) * hypergeom_upper(4, 200, 250, 0.05)) / 300)
    assert s2["upper_bound"] == pytest.approx(0.0266667, abs=1e-6)
    expected = (30 * 0.0 + 300 * s2["upper_bound"]) / 330
    assert dec["risk_upper_bound"] == pytest.approx(expected)
    assert cert["certified"] is (expected <= 0.1)
    v = verify_certificate(cert, corpus, cert_labels, pilot_labels=pilot_all_clean, keep=result.keep)
    assert v.ok, v.problems


def test_twostage_stratum_with_no_cert_labels_warns(fitted):
    corpus = make_twostage_corpus()
    pilot, cert_labels = two_stage_labels(corpus)
    pilot_clean = pilot.copy()
    pilot_clean["gold"] = 1
    # cert labels only from S=2 -> S=1 is in the pilot rule with no cert labels but fully covered by pilot
    cert_only_s2 = cert_labels
    result = run_twostage(corpus, pilot_clean, cert_only_s2, budget=0.1, delta=0.1)
    assert result.certificate["strata"][0]["n_audited"] == 0
    # now drop one S=1 pilot label so part of that stratum is covered by neither audit
    first_s1 = corpus.accepted.loc[corpus.accepted["S"] == 1, "trace_id"].astype(str).iloc[0]
    dropped = pilot_clean[pilot_clean["trace_id"] != first_s1]
    r2 = run_twostage(corpus, dropped, cert_only_s2, budget=0.1, delta=0.1)
    assert any("no certification labels" in w for w in r2.certificate["warnings"])
    s1 = r2.certificate["strata"][0]
    assert s1["upper_bound"] == pytest.approx((0 + 1 * 1.0) / 30)
    assert verify_certificate(r2.certificate, corpus, cert_only_s2, pilot_labels=dropped, keep=r2.keep).ok


def test_write_certificate_roundtrip_json(fitted, tmp_path):
    corpus, labels = fitted
    result = run_oneshot(corpus, labels, budget=0.03, delta=0.1)
    paths = write_certificate(result.certificate, tmp_path / "out", result.keep)
    assert set(paths) == {"certificate", "summary", "keep"}
    loaded = json.loads((tmp_path / "out" / "certificate.json").read_text(encoding="utf-8"))
    assert loaded == json.loads(json.dumps(result.certificate))
    keep = pd.read_csv(tmp_path / "out" / "keep.csv", dtype={"trace_id": str})
    v = verify_certificate(loaded, corpus, labels, keep=keep)
    assert v.ok, v.problems
    md = (tmp_path / "out" / "certificate.md").read_text(encoding="utf-8")
    assert md == certificate_markdown(result.certificate)
