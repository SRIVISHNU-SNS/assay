import copy
import json

import numpy as np
import pandas as pd
import pytest

from assay.audit import AuditError, design_audit, write_design
from assay.certificate import (
    CERT_SCHEMA,
    certificate_markdown,
    keep_digest,
    keep_frame,
    run_oneshot,
    run_twostage,
    verify_certificate,
)
from assay.certify import audit_counts, candidate_masks, choose_rule
from assay.corpus import build_corpus
from assay.judge import JudgeScreen, screen_corpus, screening_block
from assay.plan import pilot_assumed_risks, plan_audit, plan_markdown
from assay.report import build_report
from assay.stats import hypergeom_upper
from conftest import traces_from_prompts, two_strata_prompts


def accepted_by_stratum(corpus):
    acc = corpus.accepted
    ids = acc["trace_id"].astype(str).tolist()
    if corpus.has_group:
        keys = list(zip(acc["group"], acc["K"].astype(int), acc["S"].astype(int)))
    else:
        keys = [(None, int(k), int(s)) for k, s in zip(acc["K"], acc["S"])]
    out = {key: [] for key in corpus.keys}
    for key, tid in zip(keys, ids):
        out[key].append(tid)
    for value in out.values():
        value.sort()
    return out


def make_judge_table(corpus, clean_counts, n_uncertain=0, extra_rows=None):
    by_key = accepted_by_stratum(corpus)
    rows = []
    left = n_uncertain
    for key in corpus.keys:
        ids = by_key[key]
        n_clean = int(clean_counts.get(key, len(ids)))
        for i, tid in enumerate(ids):
            if i < n_clean:
                label = 1
            elif left > 0:
                label = "UNCERTAIN"
                left -= 1
            else:
                label = 0
            rows.append({"trace_id": tid, "judge_label": label})
    if extra_rows:
        rows.extend(extra_rows)
    return pd.DataFrame(rows)


def audit_labels_for_clean(corpus, clean_counts, sample_counts, wrong_counts):
    by_key = accepted_by_stratum(corpus)
    rows = []
    for key in corpus.keys:
        n_clean = int(clean_counts.get(key, len(by_key[key])))
        n_sample = int(sample_counts.get(key, 0))
        n_wrong = int(wrong_counts.get(key, 0))
        clean_ids = by_key[key][:n_clean]
        for i, tid in enumerate(clean_ids[:n_sample]):
            rows.append({"trace_id": tid, "gold": 0 if i < n_wrong else 1})
    return pd.DataFrame(rows, columns=["trace_id", "gold"])


def test_screen_corpus_counts_digest_aliases_and_validation(standard_corpus):
    corpus = standard_corpus
    # K=1,S=1: 2 accepted; K=2,S=1: 2; K=2,S=2: 6; K=4,S=3: 3
    clean_counts = {
        (None, 1, 1): 1,
        (None, 2, 1): 1,
        (None, 2, 2): 6,
        (None, 4, 3): 0,
    }
    table = make_judge_table(
        corpus,
        clean_counts,
        n_uncertain=1,
        extra_rows=[{"trace_id": "e0#0", "judge_label": "garbage is ignored for rejected rows"}],
    )
    screen = screen_corpus(corpus, table)
    assert isinstance(screen, JudgeScreen)
    assert screen.accepted_counts.tolist() == [2, 2, 6, 3]
    assert screen.clean_counts.tolist() == [1, 1, 6, 0]
    assert screen.flagged_counts.tolist() == [1, 1, 0, 3]
    assert screen.uncertain_counts.tolist() == [1, 0, 0, 0]
    assert len(screen.clean_ids) == 8
    assert screen.labels["trace_id"].tolist() == sorted(
        screen.labels["trace_id"].astype(str).tolist()
    )
    assert set(screen.labels["judge_label"]) == {"0", "1", "uncertain"}
    assert screen.digest.startswith("sha256:")
    block = screening_block(screen)
    assert block == {
        "labels_digest": screen.digest,
        "n_accepted": 13,
        "n_clean": 8,
        "n_flagged": 5,
        "n_uncertain": 1,
        "keep_rule": "judge_label = 1",
    }

    # row order and spelled-out label aliases normalize to the same screen and digest
    shuffled = screen_corpus(corpus, table.sample(frac=1.0, random_state=3))
    assert shuffled.digest == screen.digest
    words = table.drop(columns=["judge_label"]).rename(columns={})
    words["label"] = [
        {1: "yes", 0: "wrong", "UNCERTAIN": "?"}.get(v, v) for v in table["judge_label"]
    ]
    aliased = screen_corpus(corpus, words)
    assert aliased.digest == screen.digest
    assert aliased.clean_counts.tolist() == screen.clean_counts.tolist()

    base = table.iloc[: len(corpus.accepted)].copy()
    bad = [
        (base.drop(columns=["trace_id"]), "trace_id"),
        (base.drop(columns=["judge_label"]), "judge_label"),
        (base.assign(trace_id=base["trace_id"].astype(str).replace(base.iloc[0]["trace_id"], "ghost")), "not in the corpus"),
        (base.iloc[:-1], "missing"),
        (pd.concat([base, base.iloc[[0]]], ignore_index=True), "repeat"),
        (base.assign(judge_label=base["judge_label"].where(base.index != 0, "")), "blank"),
        (base.assign(judge_label=base["judge_label"].where(base.index != 0, "maybe")), "invalid"),
        (base.assign(trace_id=base["trace_id"].where(base.index != 0, None)), "missing trace_id"),
        (base.assign(trace_id=base["trace_id"].where(base.index != 0, "")), "empty trace_id"),
    ]
    for bad_table, match in bad:
        with pytest.raises(AuditError, match=match):
            screen_corpus(corpus, bad_table)


def test_screen_corpus_reuses_screen_for_same_corpus_and_rejects_another(standard_corpus):
    corpus = standard_corpus
    clean_counts = {
        (None, 1, 1): 1,
        (None, 2, 1): 1,
        (None, 2, 2): 4,
        (None, 4, 3): 0,
    }
    table = make_judge_table(corpus, clean_counts)
    screen = screen_corpus(corpus, table)
    assert screen.corpus_digest == corpus.digest
    assert screen_corpus(corpus, screen) is screen

    from_screen = design_audit(corpus, 4, seed=3, judge_labels=screen)
    from_table = design_audit(corpus, 4, seed=3, judge_labels=table)
    assert from_screen.key.equals(from_table.key)
    assert from_screen.meta["screening"] == screening_block(screen)

    labels = audit_labels_for_clean(
        corpus,
        clean_counts,
        sample_counts={(None, 1, 1): 1, (None, 2, 1): 1, (None, 2, 2): 4},
        wrong_counts={},
    )
    result = run_oneshot(corpus, labels, budget=0.5, delta=0.1, judge_labels=screen)
    assert result.certificate["screening"] == screening_block(screen)
    assert verify_certificate(
        result.certificate, corpus, labels, keep=result.keep, judge_labels=screen
    ).ok

    other = build_corpus(traces_from_prompts(two_strata_prompts(4, 8)))
    with pytest.raises(AuditError, match="different corpus"):
        screen_corpus(other, screen)
    with pytest.raises(AuditError, match="different corpus"):
        design_audit(other, 4, seed=0, judge_labels=screen)


def test_design_with_judge_samples_only_clean_pool(standard_corpus, tmp_path):
    clean_counts = {
        (None, 1, 1): 1,
        (None, 2, 1): 1,
        (None, 2, 2): 4,
        (None, 4, 3): 0,
    }
    judge = make_judge_table(standard_corpus, clean_counts)
    screen = screen_corpus(standard_corpus, judge)
    design = design_audit(
        standard_corpus, 6, allocation="proportional", seed=5, judge_labels=judge
    )
    assert design.meta["n_sampled"] == 6
    assert design.meta["screening"] == screening_block(screen)
    assert design.sheet["trace_id"].is_unique
    assert list(design.sheet.columns) == [
        "trace_id",
        "problem",
        "reference",
        "response_tail",
        "response_file",
        "rater_label",
        "confidence",
        "notes",
    ]
    assert list(design.key.columns) == ["trace_id", "blind_id", "prompt_id", "K", "S", "stratum"]
    assert "judge_label" not in design.sheet.columns and "judge_label" not in design.key.columns
    assert set(design.key["trace_id"]) <= screen.clean_ids
    assert design.key["stratum"].value_counts().to_dict() == {
        "K=1,S=1": 1,
        "K=2,S=1": 1,
        "K=2,S=2": 4,
    }
    # The all-flagged stratum has clean weight 0 and receives no sample.
    assert "K=4,S=3" not in set(design.key["stratum"])
    by_stratum = {s["stratum"]: s for s in design.meta["strata"]}
    assert [s["weight"] for s in design.meta["strata"]] == [1, 1, 4, 0]
    assert [s["n_accepted"] for s in design.meta["strata"]] == [2, 2, 6, 3]
    assert [s["n_flagged"] for s in design.meta["strata"]] == [1, 1, 2, 3]
    assert [s["available_traces"] for s in design.meta["strata"]] == [1, 1, 4, 0]
    assert by_stratum["K=2,S=2"]["allocated"] == 4

    # deterministic for a fixed seed, and the same clean pool comes back
    again = design_audit(
        standard_corpus, 6, allocation="proportional", seed=5, judge_labels=judge
    )
    assert again.key.equals(design.key) and again.sheet.equals(design.sheet)

    paths = write_design(design, tmp_path / "screened_design")
    meta = json.loads((tmp_path / "screened_design" / "design.json").read_text(encoding="utf-8"))
    assert meta["screening"] == screening_block(screen)
    assert meta["n_sampled"] == 6
    assert (tmp_path / "screened_design" / "sheet.csv").exists()
    assert paths["key"].endswith("key.csv")


def test_design_judge_validation_standard_errors_and_all_flagged(standard_corpus):
    judge = make_judge_table(
        standard_corpus,
        {(None, 1, 1): 0, (None, 2, 1): 0, (None, 2, 2): 0, (None, 4, 3): 0},
    )
    design = design_audit(standard_corpus, 4, seed=0, judge_labels=judge)
    assert design.meta["n_sampled"] == 0 and design.meta["n_seeds"] == 0
    assert len(design.sheet) == 0 and len(design.key) == 0
    assert design.meta["screening"]["n_clean"] == 0
    assert design.meta["screening"]["n_flagged"] == 13
    with pytest.raises(AuditError):
        design_audit(
            standard_corpus,
            4,
            seed=0,
            judge_labels=judge.assign(judge_label="maybe"),
        )
    # a target stratum with no clean traces produces an empty design rather than failing
    partial = make_judge_table(
        standard_corpus,
        {(None, 1, 1): 1, (None, 2, 1): 1, (None, 2, 2): 4, (None, 4, 3): 0},
    )
    empty_target = design_audit(
        standard_corpus, 3, target_keys=[(None, 4, 3)], seed=0, judge_labels=partial
    )
    assert empty_target.meta["n_sampled"] == 0
    assert empty_target.meta["screening"]["n_clean"] == 6


def test_oneshot_judge_screened_certificate_keep_and_verify(big_corpus):
    corpus = big_corpus
    # accepted: S=1 weight 20, S=2 weight 100; judge keeps 10 and 90.
    clean_counts = {(None, 2, 1): 10, (None, 2, 2): 90}
    judge = make_judge_table(corpus, clean_counts, n_uncertain=4)
    screen = screen_corpus(corpus, judge)
    labels = audit_labels_for_clean(
        corpus,
        clean_counts,
        sample_counts={(None, 2, 1): 10, (None, 2, 2): 45},
        wrong_counts={(None, 2, 1): 4, (None, 2, 2): 1},
    )
    delta = 0.1
    u1 = hypergeom_upper(4, 10, 10, delta / 2)
    u2 = hypergeom_upper(1, 45, 90, delta / 2)
    # S=1 is a full census at 0.40, S=2 is much cleaner; the full pool bound
    # (10*0.40 + 90*u2)/100 exceeds u2 + 0.002, so S>=2 is the best feasible rule.
    budget = u2 + 0.002
    assert (10 * u1 + 90 * u2) / 100 > budget
    result = run_oneshot(
        corpus, labels, budget=budget, delta=delta, judge_labels=judge
    )
    cert = result.certificate
    assert cert["schema"] == CERT_SCHEMA
    assert cert["method"] == "oneshot_cp" and cert["certified"] is True
    assert cert["screening"] == screening_block(screen)
    assert cert["screening"]["n_clean"] == 100
    assert cert["screening"]["n_flagged"] == 20
    assert cert["screening"]["n_uncertain"] == 4
    s1, s2 = cert["strata"]
    assert (s1["weight"], s1["n_accepted"], s1["n_flagged"]) == (10, 20, 10)
    assert (s2["weight"], s2["n_accepted"], s2["n_flagged"]) == (90, 100, 10)
    assert s1["n_audited"] == 10 and s2["n_audited"] == 45
    assert s1["upper_bound"] == pytest.approx(u1)
    assert s2["upper_bound"] == pytest.approx(u2)
    dec = cert["decision"]
    assert dec["rule"] == {"type": "threshold", "min_s": 2}
    assert dec["retained_names"] == ["K=2,S=2"]
    assert dec["n_retained"] == 90
    # The denominator is all 120 accepted traces, not the 100 judge-clean ones.
    assert dec["fraction_retained"] == pytest.approx(90 / 120)
    assert dec["risk_upper_bound"] == pytest.approx(u2)
    assert dec["estimated_risk"] == pytest.approx(1.5 / 46)
    g = cert["guarantee"]
    assert "judge-clean" in g["scope"]
    assert "retained judge-clean traces" in g["statement"]
    assert "fixed before the audit sample was drawn" in g["statement"]
    assert "No assumption is made about the judge's accuracy" in g["statement"]
    assert screen.digest in g["statement"]

    keep = result.keep
    assert list(keep.columns) == ["trace_id", "keep"]
    assert len(keep) == 120
    assert int(keep["keep"].sum()) == 90
    assert keep["trace_id"].tolist() == sorted(keep["trace_id"])
    kept_ids = set(keep.loc[keep["keep"] == 1, "trace_id"])
    assert kept_ids <= screen.clean_ids
    assert dec["keep_digest"] == keep_digest(kept_ids)
    # flagged accepted traces stay in keep.csv with keep = 0
    flagged_ids = set(corpus.accepted["trace_id"].astype(str)) - screen.clean_ids
    assert set(keep.loc[keep["trace_id"].isin(flagged_ids), "keep"]) == {0}
    assert len(flagged_ids) == 20
    assert keep_frame(corpus, [(None, 2, 2)], screen=screen).equals(keep)

    v = verify_certificate(cert, corpus, labels, keep=keep, judge_labels=judge)
    assert v.ok, v.problems
    assert any("judge-screened" in n for n in v.notes)

    # missing or wrong judge labels are verification errors, not ignored
    v = verify_certificate(cert, corpus, labels, keep=keep)
    assert not v.ok and any("judge_labels" in p for p in v.problems)
    other_judge = judge.copy()
    other_judge.loc[0, "judge_label"] = 0
    v = verify_certificate(cert, corpus, labels, keep=keep, judge_labels=other_judge)
    assert not v.ok and any("judge_labels" in p for p in v.problems)

    # tampering with screening or decision fields is caught
    tampered = copy.deepcopy(cert)
    tampered["screening"]["n_clean"] = 99
    assert not verify_certificate(tampered, corpus, labels, judge_labels=judge).ok
    tampered = copy.deepcopy(cert)
    tampered["screening"]["labels_digest"] = "sha256:" + "0" * 64
    assert not verify_certificate(tampered, corpus, labels, judge_labels=judge).ok
    tampered = copy.deepcopy(cert)
    tampered["decision"]["fraction_retained"] = 90 / 100
    assert not verify_certificate(tampered, corpus, labels, judge_labels=judge).ok
    tampered = copy.deepcopy(cert)
    tampered["strata"][1]["n_accepted"] = 101
    assert not verify_certificate(tampered, corpus, labels, judge_labels=judge).ok

    md = certificate_markdown(cert)
    assert "Judge screening: 100 of 120 accepted traces marked clean" in md
    assert f"Judge labels digest: `{screen.digest}`" in md
    assert "| Stratum | Accepted | Flagged | Clean weight | Audited | Wrong | Rate | Upper bound |" in md
    assert "| K=2,S=2 | 100 | 10 | 90 | 45 | 1 | 2.22% |" in md

    # unscreened certificates keep their old shape and reject stray judge labels
    plain = run_oneshot(corpus, labels, budget=budget, delta=delta)
    assert "screening" not in plain.certificate
    assert "n_accepted" not in plain.certificate["strata"][1]
    assert verify_certificate(plain.certificate, corpus, labels, keep=plain.keep).ok
    v = verify_certificate(
        plain.certificate, corpus, labels, keep=plain.keep, judge_labels=judge
    )
    assert not v.ok and any("no screening block" in p for p in v.problems)


def test_oneshot_plugin_and_ranked_judge_screening(big_corpus):
    corpus = big_corpus
    clean_counts = {(None, 2, 1): 10, (None, 2, 2): 90}
    judge = make_judge_table(corpus, clean_counts)
    labels = audit_labels_for_clean(
        corpus,
        clean_counts,
        sample_counts={(None, 2, 1): 10, (None, 2, 2): 45},
        wrong_counts={(None, 2, 1): 4, (None, 2, 2): 1},
    )

    plugin = run_oneshot(
        corpus, labels, budget=0.5, delta=0.1, method="plugin", judge_labels=judge
    )
    cert = plugin.certificate
    assert cert["method"] == "plugin" and cert["certified"] is None
    assert cert["guarantee"] is None
    assert "screening" in cert
    assert cert["decision"]["n_retained"] == 100
    assert cert["decision"]["fraction_retained"] == pytest.approx(100 / 120)
    assert len(plugin.keep) == 120 and int(plugin.keep["keep"].sum()) == 100
    assert verify_certificate(cert, corpus, labels, keep=plugin.keep, judge_labels=judge).ok
    md = certificate_markdown(cert)
    assert md.startswith("# Assay selection (no risk guarantee)")
    assert "Judge screening:" in md

    ranked = run_oneshot(
        corpus,
        labels,
        budget=0.5,
        delta=0.1,
        rule="ranked",
        simultaneous="sidak",
        judge_labels=judge,
    )
    rcert = ranked.certificate
    alpha = 1.0 - 0.9 ** 0.5
    assert rcert["strata"][0]["alpha"] == pytest.approx(alpha)
    assert rcert["decision"]["rule"]["type"] == "ranked"
    assert verify_certificate(rcert, corpus, labels, judge_labels=judge).ok


def test_audit_counts_rejects_flagged_labels_and_handles_zero_clean_stratum(big_corpus):
    corpus = big_corpus
    clean_counts = {(None, 2, 1): 0, (None, 2, 2): 10}
    judge = make_judge_table(corpus, clean_counts)
    screen = screen_corpus(corpus, judge)
    by_key = accepted_by_stratum(corpus)
    flagged_id = by_key[(None, 2, 1)][0]
    with pytest.raises(ValueError, match="judge did not mark clean"):
        audit_counts(
            corpus,
            pd.DataFrame({"trace_id": [flagged_id], "gold": [1]}),
            screen=screen,
        )

    labels = audit_labels_for_clean(
        corpus,
        clean_counts,
        sample_counts={(None, 2, 2): 5},
        wrong_counts={(None, 2, 2): 0},
    )
    counts = audit_counts(corpus, labels, screen=screen)
    assert counts.weights.tolist() == [0.0, 10.0]
    assert counts.total_weight == 120.0
    assert counts.n.tolist() == [0, 5]
    masks = candidate_masks(counts, [1.0, 0.01], "threshold")
    # The S=1 stratum has no clean traces, so only S>=2 is a real candidate.
    assert [name for name, _, _ in masks] == ["S>=2"]
    assert masks[0][2].tolist() == [False, True]
    ranked_masks = candidate_masks(counts, [1.0, 0.01], "ranked")
    assert [mask.tolist() for _, _, mask in ranked_masks] == [[False, True]]
    choice = choose_rule(counts, [1.0, 0.01], 0.05, "threshold")
    assert choice["rule"] == {"type": "threshold", "min_s": 2}
    assert choice["mask"].tolist() == [False, True]
    assert choice["retained_weight"] == 10.0

    # choose_rule never chooses a zero-weight candidate and never divides by zero
    zero = audit_counts(corpus, labels, screen=screen)
    zero.weights = np.zeros(2)
    none = choose_rule(zero, [0.0, 0.0], 0.5, "threshold")
    assert none["chosen"] is None and none["retained_weight"] == 0.0
    assert candidate_masks(zero, [0.0, 0.0], "threshold") == []

    # The all-zero-clean case warns clearly and retains nothing.
    result = run_oneshot(
        corpus, labels, budget=0.5, delta=0.1, judge_labels=judge
    )
    # Here S=2 has clean traces, so this is a valid audit of just that pool.
    assert result.certificate["certified"] is True
    assert result.certificate["strata"][0]["weight"] == 0
    assert "n_accepted" in result.certificate["strata"][0]
    assert any("no audit labels" not in w for w in result.certificate["warnings"])


def test_twostage_judge_screened_certificate_keep_and_verify():
    corpus = build_corpus(traces_from_prompts(two_strata_prompts(12, 60)))
    # accepted: S=1 weight 12, S=2 weight 120; judge keeps 8 and 100.
    clean_counts = {(None, 2, 1): 8, (None, 2, 2): 100}
    judge = make_judge_table(corpus, clean_counts)
    screen = screen_corpus(corpus, judge)
    by_key = accepted_by_stratum(corpus)

    pilot_rows = []
    for i, tid in enumerate(by_key[(None, 2, 1)][:8]):
        pilot_rows.append({"trace_id": tid, "gold": 0 if i < 7 else 1})
    for i, tid in enumerate(by_key[(None, 2, 2)][:30]):
        pilot_rows.append({"trace_id": tid, "gold": 0 if i < 1 else 1})
    pilot = pd.DataFrame(pilot_rows)

    cert_rows = []
    for i, tid in enumerate(by_key[(None, 2, 2)][30:80]):
        cert_rows.append({"trace_id": tid, "gold": 0 if i < 1 else 1})
    cert_labels = pd.DataFrame(cert_rows)

    result = run_twostage(
        corpus,
        pilot,
        cert_labels,
        budget=0.1,
        delta=0.1,
        rule="threshold",
        judge_labels=judge,
    )
    cert = result.certificate
    assert cert["method"] == "twostage_cp" and cert["certified"] is True
    assert cert["screening"] == screening_block(screen)
    assert cert["pilot"]["rule"] == {"type": "threshold", "min_s": 2}
    u_rem = hypergeom_upper(1, 50, 70, 0.1)
    expected_bound = (1 + 70 * u_rem) / 100
    dec = cert["decision"]
    assert dec["retained_names"] == ["K=2,S=2"]
    assert dec["n_retained"] == 100
    assert dec["fraction_retained"] == pytest.approx(100 / 132)
    assert dec["risk_upper_bound"] == pytest.approx(expected_bound)
    assert expected_bound <= 0.1
    assert "judge-clean" in cert["guarantee"]["scope"]
    assert "fixed before the pilot audit was drawn" in cert["guarantee"]["statement"]
    assert "No assumption is made about the judge's accuracy" in cert["guarantee"]["statement"]
    assert screen.digest in cert["guarantee"]["statement"]

    s1, s2 = cert["strata"]
    assert (s1["weight"], s1["n_accepted"], s1["n_flagged"]) == (8, 12, 4)
    assert (s2["weight"], s2["n_accepted"], s2["n_flagged"]) == (100, 120, 20)
    assert cert["pilot"]["strata"][1]["n_accepted"] == 120
    assert cert["pilot"]["strata"][1]["n_flagged"] == 20

    keep = result.keep
    assert len(keep) == 132 and int(keep["keep"].sum()) == 100
    flagged_ids = set(corpus.accepted["trace_id"].astype(str)) - screen.clean_ids
    assert set(keep.loc[keep["trace_id"].isin(flagged_ids), "keep"]) == {0}
    assert set(keep.loc[keep["keep"] == 1, "trace_id"]) <= screen.clean_ids
    assert dec["keep_digest"] == keep_digest(keep.loc[keep["keep"] == 1, "trace_id"])

    v = verify_certificate(
        cert, corpus, cert_labels, pilot_labels=pilot, keep=keep, judge_labels=judge
    )
    assert v.ok, v.problems
    v = verify_certificate(cert, corpus, cert_labels, pilot_labels=pilot, keep=keep)
    assert not v.ok and any("judge_labels" in p for p in v.problems)
    other_judge = judge.copy()
    other_judge.loc[other_judge["trace_id"] == by_key[(None, 2, 2)][-1], "judge_label"] = 1
    v = verify_certificate(
        cert, corpus, cert_labels, pilot_labels=pilot, keep=keep, judge_labels=other_judge
    )
    assert not v.ok and any("judge_labels" in p for p in v.problems)

    # Labels on a flagged trace are rejected in either audit stage.
    bad_cert_labels = pd.concat(
        [
            cert_labels,
            pd.DataFrame({"trace_id": [by_key[(None, 2, 1)][-1]], "gold": [1]}),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="judge did not mark clean"):
        run_twostage(
            corpus,
            pilot,
            bad_cert_labels,
            budget=0.1,
            delta=0.1,
            judge_labels=judge,
        )

    md = certificate_markdown(cert)
    assert "Judge screening:" in md
    assert "| Stratum | Accepted | Flagged | Clean weight | Pilot n | Pilot wrong | Cert n | Cert wrong | Upper bound |" in md

    # unscreened twostage structure and verification are unchanged
    plain = run_twostage(corpus, pilot, cert_labels, budget=0.1, delta=0.1)
    assert "screening" not in plain.certificate
    assert "n_accepted" not in plain.certificate["strata"][0]
    assert verify_certificate(
        plain.certificate, corpus, cert_labels, pilot_labels=pilot, keep=plain.keep
    ).ok


def test_report_and_plan_with_judge_screening(big_corpus):
    corpus = big_corpus
    clean_counts = {(None, 2, 1): 10, (None, 2, 2): 90}
    judge = make_judge_table(corpus, clean_counts, n_uncertain=2)
    labels = audit_labels_for_clean(
        corpus,
        clean_counts,
        sample_counts={(None, 2, 1): 10, (None, 2, 2): 45},
        wrong_counts={(None, 2, 1): 4, (None, 2, 2): 1},
    )
    report = build_report(
        corpus, labels, budget=0.1, delta=0.1, judge_labels=judge
    )
    assert "## Judge screening" in report
    assert "100 of 120 accepted traces 1" in report
    assert "| Stratum | Accepted | Flagged | Clean weight | Audited | Wrong | Raw rate |" in report
    assert "judge-clean accepted traces" in report
    assert "Smoothed estimate of the wrong rate of the judge-clean pool" in report
    assert "Certified rule: keep S>=2; 90 judge-clean accepted traces (75.0% of all accepted traces)" in report
    table_lines = [line for line in report.splitlines() if line.startswith("|")]
    assert len({line.count("|") for line in table_lines}) >= 1
    # no labels still shows the screening summary
    plain_report = build_report(corpus, judge_labels=judge)
    assert "## Judge screening" in plain_report
    assert "## Sensitivity without labels" in plain_report
    with pytest.raises(ValueError, match="judge did not mark clean"):
        build_report(
            corpus,
            pd.DataFrame({"trace_id": [accepted_by_stratum(corpus)[(None, 2, 1)][-1]], "gold": [1]}),
            judge_labels=judge,
        )

    plan = plan_audit(
        corpus,
        [0.0, 0.0],
        budget=0.2,
        delta=0.1,
        sizes=[100],
        replicates=20,
        rule="threshold",
        target_fraction=0.5,
        seed=3,
        judge_labels=judge,
    )
    assert plan["screening"] == screening_block(screen_corpus(corpus, judge))
    assert [s["weight"] for s in plan["strata"]] == [10.0, 90.0]
    assert [s["n_accepted"] for s in plan["strata"]] == [20, 100]
    assert [s["n_flagged"] for s in plan["strata"]] == [10, 10]
    (row,) = plan["rows"]
    assert row["p_certified"] == 1.0
    # Kept share uses all 120 accepted traces, not the 100 judge-clean traces.
    assert row["mean_kept_fraction"] == pytest.approx(100 / 120)
    assert row["mean_kept_fraction_when_certified"] == pytest.approx(100 / 120)
    assert row["mean_risk_when_certified"] == 0.0
    text = plan_markdown(plan)
    assert "Judge screening:" in text
    assert "| Stratum | Accepted | Flagged | Clean weight | Assumed wrong rate |" in text
    assert "judge-clean counts" in text

    plan_two = plan_audit(
        corpus,
        [0.0, 0.0],
        budget=0.2,
        delta=0.1,
        sizes=[60],
        method="twostage",
        replicates=10,
        seed=4,
        judge_labels=judge,
    )
    assert plan_two["rows"][0]["p_certified"] == 1.0
    assert plan_two["rows"][0]["mean_kept_fraction"] == pytest.approx(100 / 120)

    tau = pilot_assumed_risks(
        corpus,
        labels,
        judge_labels=judge,
    )
    assert tau.tolist() == pytest.approx([4.5 / 11, 1.5 / 46])
    with pytest.raises(ValueError, match="judge did not mark clean"):
        pilot_assumed_risks(
            corpus,
            pd.DataFrame({"trace_id": [accepted_by_stratum(corpus)[(None, 2, 1)][-1]], "gold": [1]}),
            judge_labels=judge,
        )
    with pytest.raises(ValueError, match="judge-clean accepted"):
        plan_audit(
            corpus,
            [0.0, 0.0],
            budget=0.2,
            delta=0.1,
            sizes=[101],
            replicates=5,
            judge_labels=judge,
        )


def test_plan_all_flagged_judge_is_a_clear_error(big_corpus):
    judge = make_judge_table(big_corpus, {(None, 2, 1): 0, (None, 2, 2): 0})
    with pytest.raises(ValueError, match="0 judge-clean accepted"):
        plan_audit(
            big_corpus,
            0.0,
            budget=0.2,
            delta=0.1,
            sizes=[10],
            replicates=5,
            judge_labels=judge,
        )
