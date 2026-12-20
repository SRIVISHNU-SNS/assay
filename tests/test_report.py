import pandas as pd
import pytest

from assay.corpus import build_corpus
from assay.report import breakeven_fpr, build_report, implied_risk
from conftest import labels_for, traces_from_prompts


def _table_widths_consistent(markdown: str) -> bool:
    block: list[str] = []
    for line in markdown.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line)
        elif block:
            widths = {part.replace("\\|", "").count("|") for part in block}
            if len(widths) != 1:
                return False
            block = []
    return True


def test_implied_risk_and_breakeven():
    assert implied_risk(0.8, 0.95, 0.05) == pytest.approx(0.05 * 0.15 / (0.90 * 0.8))
    assert implied_risk(0.8, 0.95, 0.8) == pytest.approx(1.0)
    assert implied_risk(0.8, 0.95, 0.0) == 0.0
    assert implied_risk(0.8, 0.95, 0.9) is None  # false accept above observed acceptance
    assert implied_risk(0.8, 0.7, 0.05) is None  # true accept below observed acceptance
    assert implied_risk(0.8, 0.9, 0.9) is None  # f >= t
    assert implied_risk(0.8, 0.0, 0.0) is None
    assert implied_risk(0.0, 0.95, 0.05) is None

    f_star = breakeven_fpr(0.8, 0.95, 0.05)
    assert f_star == pytest.approx(0.2)
    assert implied_risk(0.8, 0.95, f_star) == pytest.approx(0.05)
    assert breakeven_fpr(0.9, 0.8, 0.05) is None
    assert breakeven_fpr(0.8, 0.0, 0.05) is None
    assert breakeven_fpr(0.8, 0.95, 0.5) == pytest.approx(0.5 * 0.8 * 0.95 / (0.95 - 0.8 * 0.5))


def test_report_without_labels(standard_corpus):
    text = build_report(standard_corpus, budget=0.05)
    assert text.startswith("# Assay report") and text.endswith("\n")
    assert "9 prompts, 18 traces, 13 accepted by the verifier (72.2% of traces)." in text
    assert "1 prompts (11.1%) had no accepted trace" in text
    assert "## Sensitivity without labels" in text
    assert "q = 0.722" in text
    assert "false accept f \\ true accept t" in text
    assert "## Audit" not in text
    assert "break-even false accept f" in text
    # implied risk at t=0.95, f=0.02: 0.02 * (0.95 - 0.7222) / (0.93 * 0.7222) = 0.00679
    assert "0.68%" in text
    assert _table_widths_consistent(text)


def test_report_with_partial_labels_and_certified_rule(standard_corpus):
    # label every trace of K=2,S=2 (6 correct) and K=4,S=3 (3 correct); S=1 strata stay unaudited.
    # Both labelled strata are fully audited and clean, so their bounds are exactly 0.0
    # and the unaudited strata keep bound 1.0. Weights: 2, 2, 6, 3.
    # S>=1: (2 + 2 + 0 + 0) / 13 = 0.308 > 0.25; S>=2: (0 + 0) / 9 = 0.0 <= 0.25.
    acc = standard_corpus.accepted
    ids = acc.loc[(acc["S"] == 2) | (acc["S"] == 3), "trace_id"].astype(str).tolist()
    labels = pd.DataFrame({"trace_id": ids, "gold": 1})
    text = build_report(standard_corpus, labels, budget=0.25, delta=0.1, rule="threshold")
    assert "## Audit" in text
    assert "9 labels, 0 of them wrong (0.0% of labelled traces)." in text
    assert "Smoothed estimate of the wrong rate of the full accepted pool (unaudited strata count as wholly wrong)" in text
    assert "Strata with no labels get an upper bound of 1.0" in text
    assert "K=1,S=1, K=2,S=1" in text
    assert "No candidate rule is certified" not in text
    assert "Certified rule: keep S>=2; 9 accepted traces (69.2%) with an upper bound of 0.00% wrong" in text
    assert _table_widths_consistent(text)


def test_report_no_certified_rule_and_ranked(standard_corpus):
    # every stratum is labelled: census wrong rates are 0.5, 0.5, 0.333 and 0.333,
    # all above the 5% budget, so no threshold candidate is certified.
    labels = labels_for(
        standard_corpus, {(None, 1, 1): 1, (None, 2, 1): 1, (None, 2, 2): 2, (None, 4, 3): 1}
    )
    text = build_report(standard_corpus, labels, budget=0.05, delta=0.1, rule="threshold")
    assert "No candidate rule is certified at budget 5.0% with these labels." in text
    assert "unaudited strata count as wholly wrong" not in text  # every stratum was labelled
    assert "13 labels, 5 of them wrong (38.5% of labelled traces)." in text
    assert _table_widths_consistent(text)

    ranked = build_report(standard_corpus, labels, budget=0.05, delta=0.1, rule="ranked", simultaneous="sidak")
    assert "| top 1 |" in ranked and "| top 2 |" in ranked
    assert "sidak calibration" in ranked
    assert _table_widths_consistent(ranked)


def test_report_with_grouped_corpus():
    prompts = {"a0": [True, True], "a1": [True, False], "b0": [True, True], "b1": [True, True]}
    groups = {"a0": "math", "a1": "math", "b0": "code", "b1": "code"}
    corpus = build_corpus(traces_from_prompts(prompts, groups=groups))
    labels = labels_for(corpus, {("math", 2, 1): 1})
    text = build_report(corpus, labels, budget=0.5)
    # a bare pipe inside a table cell would split the column, so tables escape it
    assert "`code\\|K=2,S=2`" in text
    assert "`math\\|K=2,S=1`" in text
    assert "`math\\|K=2,S=2`" in text
    assert _table_widths_consistent(text)
