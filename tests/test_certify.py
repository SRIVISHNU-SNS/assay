import numpy as np
import pandas as pd
import pytest

from assay.certify import (
    AuditCounts,
    audit_counts,
    candidate_masks,
    choose_rule,
    plugin_scores,
    simultaneous_bounds,
)
from assay.corpus import build_corpus
from assay.stats import hypergeom_upper
from conftest import labels_for, traces_from_prompts


def test_audit_counts_join_and_validation(standard_corpus):
    wrong = {(None, 1, 1): 0, (None, 2, 1): 1, (None, 2, 2): 2, (None, 4, 3): 1}
    labels = labels_for(standard_corpus, wrong)
    counts = audit_counts(standard_corpus, labels)
    assert counts.keys == standard_corpus.keys
    assert counts.n.tolist() == [2, 2, 6, 3]
    assert counts.x.tolist() == [0, 1, 2, 1]
    assert counts.weights.tolist() == [2, 2, 6, 3]
    assert counts.n_prompts.tolist() == [2, 2, 3, 1]
    assert counts.m == 4 and counts.n_labels == 13 and counts.n_wrong == 4

    # partial labels are allowed: strata without labels have n = 0
    partial_ids = set(standard_corpus.accepted.loc[standard_corpus.accepted["S"] == 1, "trace_id"].astype(str))
    partial_ids.add("a0#0")  # one trace from K=2,S=2
    partial = labels[labels["trace_id"].isin(partial_ids)]
    c2 = audit_counts(standard_corpus, partial)
    assert c2.n.tolist() == [2, 2, 1, 0]
    assert c2.n_labels == 5 and int((c2.n == 0).sum()) == 1

    with pytest.raises(ValueError, match="empty"):
        audit_counts(standard_corpus, labels.iloc[:0])
    with pytest.raises(ValueError, match="duplicate"):
        audit_counts(standard_corpus, pd.concat([labels, labels.iloc[[0]]]))
    with pytest.raises(ValueError, match="not in the corpus"):
        audit_counts(standard_corpus, pd.DataFrame({"trace_id": ["ghost"], "gold": [1]}))
    with pytest.raises(ValueError, match="rejected"):
        audit_counts(standard_corpus, pd.DataFrame({"trace_id": ["e0#0"], "gold": [1]}))
    with pytest.raises(ValueError):
        audit_counts(standard_corpus, pd.DataFrame({"trace_id": ["a0#0"], "gold": [2]}))
    with pytest.raises(ValueError):
        audit_counts(standard_corpus, pd.DataFrame({"trace_id": ["a0#0"], "gold": [np.nan]}))
    with pytest.raises(ValueError):
        audit_counts(standard_corpus, pd.DataFrame({"trace_id": ["a0#0"], "label": [1]}))


def test_plugin_scores_and_simultaneous_bounds(standard_corpus):
    # strata weights are K=1,S=1: 2, K=2,S=1: 2, K=2,S=2: 6, K=4,S=3: 3.
    # Label one of two traces in K=1,S=1 (wrong) and three of six in K=2,S=2
    # (one wrong); the other two strata stay unaudited.
    labels = labels_for(standard_corpus, {(None, 1, 1): 1, (None, 2, 2): 1})
    acc = standard_corpus.accepted
    k1 = acc.loc[acc["K"] == 1, "trace_id"].astype(str).sort_values().tolist()
    k2s2 = acc.loc[acc["S"] == 2, "trace_id"].astype(str).sort_values().tolist()[:3]
    labels = labels[labels["trace_id"].isin(k1[:1] + k2s2)]
    counts = audit_counts(standard_corpus, labels)
    assert counts.n.tolist() == [1, 0, 3, 0]
    assert counts.x.tolist() == [1, 0, 1, 0]
    est = plugin_scores(counts)
    assert est[0] == pytest.approx(1.5 / 2)  # jeffreys_rate(1, 1)
    assert est[1] == pytest.approx(1.0)  # unaudited stratum counts as wholly wrong
    assert est[2] == pytest.approx(1.5 / 4)  # jeffreys_rate(1, 3)
    assert est[3] == pytest.approx(1.0)

    upper, alpha = simultaneous_bounds(counts, 0.1, "bonferroni")
    assert np.allclose(alpha, 0.025)
    assert upper[1] == 1.0 and upper[3] == 1.0
    # one of one audited traces wrong: the bound is vacuous
    assert upper[0] == 1.0
    # hypergeometric bound: 1 wrong of 3 sampled from 6 allows at most 4 of 6 wrong
    assert upper[2] == pytest.approx(hypergeom_upper(1, 3, 6, 0.025))
    assert upper[2] == pytest.approx(4 / 6)
    upper_s, alpha_s = simultaneous_bounds(counts, 0.1, "sidak")
    assert np.allclose(alpha_s, 1 - 0.9 ** 0.25)
    assert upper_s[0] <= upper[0] and upper_s[2] <= upper[2]
    with pytest.raises(ValueError):
        simultaneous_bounds(counts, 0.1, "holm")


def test_candidate_masks_threshold_and_ranked(standard_corpus):
    labels = labels_for(standard_corpus, {})
    counts = audit_counts(standard_corpus, labels)
    score = np.array([0.2, 0.2, 0.05, 0.01])

    thresh = candidate_masks(counts, score, "threshold")
    assert [name for name, _, _ in thresh] == ["S>=1", "S>=2", "S>=3"]
    assert [desc for _, desc, _ in thresh] == [
        {"type": "threshold", "min_s": 1},
        {"type": "threshold", "min_s": 2},
        {"type": "threshold", "min_s": 3},
    ]
    assert [mask.tolist() for _, _, mask in thresh] == [
        [True, True, True, True],
        [False, False, True, True],
        [False, False, False, True],
    ]

    ranked = candidate_masks(counts, score, "ranked")
    # ascending score; ties broken by canonical stratum order
    assert [name for name, _, _ in ranked] == ["top 1", "top 2", "top 3", "top 4"]
    assert ranked[0][2].tolist() == [False, False, False, True]
    assert ranked[1][2].tolist() == [False, False, True, True]
    assert ranked[2][2].tolist() == [True, False, True, True]
    assert ranked[3][2].tolist() == [True, True, True, True]
    order = ranked[0][1]["order"]
    assert order == ["K=4,S=3", "K=2,S=2", "K=1,S=1", "K=2,S=1"]

    with pytest.raises(ValueError):
        candidate_masks(counts, score, "bogus")


def test_choose_rule_threshold_and_ranked(standard_corpus):
    labels = labels_for(standard_corpus, {})
    counts = audit_counts(standard_corpus, labels)
    # weights [2, 2, 6, 3], total 13
    score = np.array([0.0, 0.5, 0.002, 0.1])
    choice = choose_rule(counts, score, 0.05, "threshold")
    assert choice["rule"] == {"type": "threshold", "min_s": 2}
    assert choice["mask"].tolist() == [False, False, True, True]
    assert choice["retained_weight"] == 9.0
    assert choice["risk_score"] == pytest.approx((6 * 0.002 + 3 * 0.1) / 9)
    assert choice["chosen"] == 1
    assert [c["feasible"] for c in choice["candidates"]] == [False, True, False]
    assert [c["chosen"] for c in choice["candidates"]] == [False, True, False]

    # nothing fits
    none = choose_rule(counts, np.full(4, 0.5), 0.1, "threshold")
    assert none["chosen"] is None and none["rule"] is None
    assert none["mask"].tolist() == [False, False, False, False]
    assert none["retained_weight"] == 0.0 and none["risk_score"] == 0.0

    # ranked keeps the cleanest prefix within budget: order 3? scores [0, .5, .002, .1]
    # order: idx0 (0.0), idx2 (.002), idx3 (.1), idx1 (.5)
    # prefix 1: 2*0/2 = 0 ok; prefix 2: (0 + 6*.002)/8=0.0015 ok;
    # prefix 3: (0.012 + 0.3)/11=0.02836 ok; prefix 4: +2*0.5=1.028/13=0.079 > 0.05
    r = choose_rule(counts, score, 0.05, "ranked")
    assert r["mask"].tolist() == [True, False, True, True]
    assert r["rule"] == {"type": "ranked", "order": ["K=1,S=1", "K=2,S=2", "K=4,S=3", "K=2,S=1"]}
    assert r["retained_weight"] == 11.0
    assert r["risk_score"] == pytest.approx((6 * 0.002 + 3 * 0.1) / 11)

    with pytest.raises(ValueError):
        choose_rule(counts, score, 0.0)
    with pytest.raises(ValueError):
        choose_rule(counts, score, 1.0)
    with pytest.raises(ValueError):
        choose_rule(counts, score, 0.05, "bogus")


def test_choose_rule_with_group_strata():
    prompts = {"a0": [True, True], "a1": [True, False], "b0": [True, True]}
    groups = {"a0": "math", "a1": "math", "b0": "code"}
    corpus = build_corpus(traces_from_prompts(prompts, groups=groups))
    labels = labels_for(corpus, {})
    counts = audit_counts(corpus, labels)
    assert counts.keys == [("code", 2, 2), ("math", 2, 1), ("math", 2, 2)]
    score = np.array([0.08, 0.04, 0.01])
    choice = choose_rule(counts, score, 0.05, "threshold")
    # weights: code=2, math S=1=1, math S=2=2
    # S>=1: (2*.08+1*.04+2*.01)/5 = 0.044 ok ; S>=2: (2*.08+2*.01)/4=0.045 ok -> both feasible, same
    # weight 5 chosen (full set)
    assert choice["mask"].tolist() == [True, True, True]
    choice = choose_rule(counts, np.array([0.08, 0.04, 0.01]), 0.045, "threshold")
    assert choice["mask"].tolist() == [True, True, True]
    choice = choose_rule(counts, np.array([0.09, 0.04, 0.01]), 0.045, "threshold")
    # S>=1 = (0.18+0.04+0.02)/5 = 0.048 > .045; S>=2 = (0.18+0.02)/4 = 0.05 > .045 -> none
    assert choice["chosen"] is None


def test_audit_counts_with_manual_dataclass():
    counts = AuditCounts(
        keys=[(None, 2, 1), (None, 2, 2)],
        weights=np.array([10.0, 20.0]),
        n_prompts=np.array([10, 10]),
        n=np.array([5, 0]),
        x=np.array([1, 0]),
    )
    est = plugin_scores(counts)
    assert est.tolist() == pytest.approx([1.5 / 6, 1.0])
    upper, _ = simultaneous_bounds(counts, 0.1)
    assert upper[0] == pytest.approx(hypergeom_upper(1, 5, 10, 0.05))
    assert upper[1] == 1.0
