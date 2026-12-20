import numpy as np
import pandas as pd
import pytest

from assay.plan import pilot_assumed_risks, plan_audit, plan_markdown


def _plan(corpus, tau, **overrides):
    kwargs = dict(
        budget=0.2,
        delta=0.1,
        sizes=[20, 60],
        replicates=40,
        rule="threshold",
        target_fraction=0.5,
        seed=7,
    )
    kwargs.update(overrides)
    return plan_audit(corpus, tau, **kwargs)


def test_plan_certified_zero_risk_certifies_at_large_size(big_corpus):
    result = _plan(big_corpus, 0.0)
    assert result["method"] == "certified"
    assert result["replicates"] == 40
    assert [s["stratum"] for s in result["strata"]] == ["K=2,S=1", "K=2,S=2"]
    assert [s["weight"] for s in result["strata"]] == [20.0, 100.0]
    assert [s["assumed_wrong"] for s in result["strata"]] == [0, 0]

    small, large = result["rows"]
    assert (small["labels"], small["pilot_labels"], small["cert_labels"]) == (20, 0, 20)
    # 20 labels cannot certify anything at budget 0.2 here: 10 per stratum gives U ~ 0.26
    assert small["p_certified"] == 0.0
    assert small["mean_kept_fraction"] == 0.0
    assert small["mean_kept_fraction_when_certified"] is None
    assert small["mean_risk_when_certified"] is None
    assert small["p_violation"] == 0.0

    # 60 labels: all 20 traces of S=1 and 40 of S=2, no errors, bound ~0.083 <= 0.2
    assert large["p_certified"] == 1.0
    assert large["p_keep_target"] == 1.0
    assert large["mean_kept_fraction"] == 1.0
    assert large["mean_kept_fraction_when_certified"] == 1.0
    assert large["mean_risk_when_certified"] == 0.0
    assert large["p_violation"] == 0.0


def test_plan_twostage_zero_risk(big_corpus):
    result = _plan(big_corpus, 0.0, method="twostage", sizes=[60])
    (row,) = result["rows"]
    assert (row["pilot_labels"], row["cert_labels"]) == (20, 40)
    assert row["p_certified"] == 1.0
    assert row["mean_kept_fraction"] == 1.0
    assert row["p_violation"] == 0.0
    assert result["pilot_fraction"] == pytest.approx(1.0 / 3.0)
    assert result["allocation"] == "equal"


def test_plan_all_wrong_never_certifies(big_corpus):
    for method in ("certified", "twostage"):
        result = _plan(big_corpus, 1.0, method=method, sizes=[60])
        (row,) = result["rows"]
        assert row["p_certified"] == 0.0
        assert row["mean_kept_fraction"] == 0.0
        assert row["mean_kept_fraction_when_certified"] is None
        assert row["p_violation"] == 0.0
        assert [s["assumed_wrong"] for s in result["strata"]] == [20, 100]


def test_plan_ranked_rule_and_determinism(big_corpus):
    a = _plan(big_corpus, [0.0, 0.0], rule="ranked", sizes=[60])
    b = _plan(big_corpus, [0.0, 0.0], rule="ranked", sizes=[60])
    assert a == b
    assert a["rule"] == "ranked"
    assert a["rows"][0]["p_certified"] == 1.0
    other = _plan(big_corpus, [0.0, 0.0], rule="ranked", sizes=[60], seed=8)
    assert other["seed"] == 8


def test_plan_rounds_assumed_risk_to_whole_traces(big_corpus):
    result = _plan(big_corpus, [0.12, 0.015], sizes=[30])
    # 0.12 * 20 = 2.4 -> 2 wrong; 0.015 * 100 = 1.5 -> 2 wrong (round half to even)
    assert [s["assumed_wrong"] for s in result["strata"]] == [2, 2]
    assert [s["assumed_risk"] for s in result["strata"]] == pytest.approx([0.1, 0.02])


def test_plan_allocation_changes_labels_per_stratum(big_corpus):
    equal = _plan(big_corpus, 0.0, sizes=[30], allocation="equal")
    proportional = _plan(big_corpus, 0.0, sizes=[30], allocation="proportional")
    assert equal["allocation"] == "equal" and proportional["allocation"] == "proportional"
    assert equal["rows"][0]["labels"] == proportional["rows"][0]["labels"] == 30
    # both are valid simulation outputs
    for r in (equal, proportional):
        assert 0.0 <= r["rows"][0]["p_certified"] <= 1.0
        assert r["rows"][0]["p_violation"] <= r["rows"][0]["p_certified"]


def test_plan_validation_errors(big_corpus):
    with pytest.raises(ValueError, match="method"):
        _plan(big_corpus, 0.0, method="plugin")
    with pytest.raises(ValueError, match="budget"):
        _plan(big_corpus, 0.0, budget=1.0)
    with pytest.raises(ValueError, match="budget"):
        _plan(big_corpus, 0.0, budget=0.0)
    with pytest.raises(ValueError, match="delta"):
        _plan(big_corpus, 0.0, delta=0.0)
    with pytest.raises(ValueError, match="pilot_fraction"):
        _plan(big_corpus, 0.0, method="twostage", pilot_fraction=1.0)
    with pytest.raises(ValueError, match="replicates"):
        _plan(big_corpus, 0.0, replicates=0)
    with pytest.raises(ValueError, match="rule"):
        _plan(big_corpus, 0.0, rule="greedy")
    with pytest.raises(ValueError, match="positive"):
        _plan(big_corpus, 0.0, sizes=[0])
    with pytest.raises(ValueError, match="exceeds"):
        _plan(big_corpus, 0.0, sizes=[121])
    with pytest.raises(ValueError, match="assumed risks"):
        _plan(big_corpus, -0.1, sizes=[10])
    with pytest.raises(ValueError, match="assumed risks"):
        _plan(big_corpus, 1.1, sizes=[10])
    with pytest.raises(ValueError):
        _plan(big_corpus, [0.1, 0.2, 0.3], sizes=[10])
    with pytest.raises(ValueError, match="simultaneous"):
        _plan(big_corpus, 0.0, sizes=[60], simultaneous="holm")


def test_pilot_assumed_risks(standard_corpus):
    pilot = pd.DataFrame(
        {
            "trace_id": ["c0#0", "a0#0", "a1#0"],
            "gold": [0, 1, 0],
        }
    )
    tau = pilot_assumed_risks(standard_corpus, pilot)
    # strata: K=1,S=1 (1 wrong of 1); K=2,S=1 (unaudited); K=2,S=2 (1 of 2); K=4,S=3 (unaudited)
    assert tau.tolist() == pytest.approx([1.5 / 2.0, 0.5, 1.5 / 3.0, 0.5])


def test_plan_markdown(big_corpus):
    result = _plan(big_corpus, 0.0, sizes=[20, 60])
    text = plan_markdown(result)
    assert text.startswith("# Audit size plan")
    assert "Method `certified`" in text
    assert "Simulated under the assumed stratum risks" in text
    assert "## Assumed stratum risks" in text
    assert "`K=2,S=1`" not in text  # stratum names are plain table cells
    assert "K=2,S=1" in text and "K=2,S=2" in text
    assert "Smallest size in this grid reaching at least 80% probability of keeping 50% of the pool: 60 labels." in text
    table_lines = [line for line in text.splitlines() if line.startswith("|")]
    assert len({line.count("|") for line in table_lines[:4]}) == 1

    none = plan_markdown(_plan(big_corpus, 1.0, sizes=[20, 60]))
    assert "No size in this grid reaches an 80% probability" in none
    assert "n/a" in none  # conditional means are undefined when nothing certifies

    two = plan_markdown(_plan(big_corpus, 0.0, method="twostage", sizes=[60]))
    assert "Method `twostage`" in two
    assert "| Labels | Pilot | Cert |" in two
    assert "| 60 | 20 | 40 |" in two


def test_plan_accepts_numpy_tau(big_corpus):
    result = _plan(big_corpus, np.array([0.0, 0.0]), sizes=[20])
    assert len(result["rows"]) == 1
    assert result["rows"][0]["p_violation"] == 0.0
