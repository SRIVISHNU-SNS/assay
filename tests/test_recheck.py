import copy
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from assay.audit import (
    AuditError,
    design_audit,
    labels_digest,
    write_design,
)
from assay.certificate import (
    certificate_markdown,
    run_oneshot,
    verify_certificate,
)
from assay.certify import audit_counts
from assay.cli import main
from assay.corpus import build_corpus
from assay.proof import read_proof_pack, verify_proof_pack, write_proof_pack
from assay.recheck import design_recheck, recheck_bounds
from assay.stats import hypergeom_upper, simultaneous_alphas
from conftest import (
    labels_for,
    standard_prompts,
    traces_from_prompts,
)


def _filled_sheet(key, labels, flip=()):
    """Build a completed rater sheet from a key and a trace_id -> gold map."""
    ids = set(key["trace_id"].astype(str))
    missing = sorted(ids - set(labels["trace_id"].astype(str)))
    if missing:
        raise AssertionError(f"key has trace ids without labels: {missing[:3]}")
    gold = dict(zip(labels["trace_id"].astype(str), labels["gold"].astype(int)))
    flips = set(flip)
    sheet = pd.DataFrame({"trace_id": key["blind_id"].astype(str)})
    sheet["rater_label"] = [
        str(1 - gold[tid]) if tid in flips else str(gold[tid])
        for tid in key["trace_id"].astype(str)
    ]
    return sheet


@pytest.fixture
def audited_design(big_corpus, tmp_path):
    design = design_audit(big_corpus, 120, allocation="proportional", seed=11)
    audit_dir = tmp_path / "audit"
    write_design(design, audit_dir)
    labels = labels_for(big_corpus, {(None, 2, 1): 2, (None, 2, 2): 2})
    labels["source"] = "rater_a"
    return big_corpus, labels, design, audit_dir


def test_recheck_design_is_blinded_srswor_and_deterministic(audited_design, tmp_path):
    corpus, labels, original, audit_dir = audited_design
    first = design_recheck(audit_dir, labels, 30, seed=7, allocation="proportional")
    again = design_recheck(audit_dir, labels, 30, seed=7, allocation="proportional")
    other = design_recheck(audit_dir, labels, 30, seed=8, allocation="proportional")

    assert first.meta["stage"] == "recheck"
    assert first.meta["n_requested"] == 30 and first.meta["n_sampled"] == 30
    assert first.meta["source_labels_digest"] == labels_digest(labels)
    assert first.meta["source_corpus_digest"] == corpus.digest
    assert "warnings" not in first.meta
    assert first.sheet.equals(again.sheet)
    assert first.key.equals(again.key)
    assert first.responses == again.responses
    assert not first.key.equals(other.key)

    key = first.key
    assert len(key) == 30
    assert key["trace_id"].astype(str).nunique() == 30
    assert key["blind_id"].astype(str).nunique() == 30
    assert set(key["trace_id"].astype(str)) <= set(labels["trace_id"].astype(str))
    assert not (set(key["blind_id"].astype(str)) & set(key["trace_id"].astype(str)))
    assert all(len(b) == 8 for b in key["blind_id"].astype(str))

    # The sample is a subset of the audited labels in each stratum and respects allocation.
    label_gold = dict(zip(labels["trace_id"].astype(str), labels["gold"].astype(int)))
    assert len(set(key["trace_id"].astype(str))) == 30
    for row in first.meta["strata"]:
        stratum_label = row["stratum"]
        expected_labels = 20 if stratum_label == "K=2,S=1" else 100
        assert row["audit_labels"] == expected_labels
        assert row["sampled"] == row["allocated"]
        if row["sampled"] > 0:
            stratum_ids = set(
                key.loc[key["stratum"] == stratum_label, "trace_id"].astype(str)
            )
            assert len(stratum_ids) == row["sampled"]
            assert stratum_ids <= set(labels["trace_id"].astype(str))
            assert all(tid in label_gold for tid in stratum_ids)

    # Response files carry the original full response text under the new blind ids.
    orig_key = original.key
    orig_blind = dict(zip(orig_key["trace_id"].astype(str), orig_key["blind_id"].astype(str)))
    for new_blind, real_tid in zip(key["blind_id"].astype(str), key["trace_id"].astype(str)):
        row = first.sheet.loc[first.sheet["trace_id"] == new_blind].iloc[0]
        expected = original.responses[f"{orig_blind[real_tid]}.txt"]
        assert row["response_file"] == f"responses/{new_blind}.txt"
        assert first.responses[f"{new_blind}.txt"] == expected
        assert row["response_tail"] == expected[-3000:]

    out = tmp_path / "recheck"
    write_design(first, out)
    for name in ("sheet.csv", "key.csv", "design.json", "RATER_INSTRUCTIONS.md", "rater.html"):
        assert (out / name).exists()
    assert len(list((out / "responses").glob("*.txt"))) == 30
    html = (out / "rater.html").read_text(encoding="utf-8")
    for real_tid in key["trace_id"].astype(str).tolist()[:5]:
        assert real_tid not in html


def test_recheck_design_caps_at_resolved_labels_and_rejects_bad_inputs(
    audited_design, tmp_path
):
    corpus, labels, original, audit_dir = audited_design
    small = labels.iloc[:25].reset_index(drop=True)
    requested = design_recheck(audit_dir, small, 100, seed=3)
    assert requested.meta["n_sampled"] == 25
    assert set(requested.key["trace_id"].astype(str)) == set(small["trace_id"].astype(str))
    assert requested.meta["warnings"] and "Only 25 of 100" in requested.meta["warnings"][0]

    # Only resolved labels are eligible; an unresolved label is simply not in the pool.
    dropped = labels.iloc[1:].reset_index(drop=True)
    partial = design_recheck(audit_dir, dropped, 100, seed=3)
    assert labels["trace_id"].iloc[0] not in set(partial.key["trace_id"].astype(str))

    with pytest.raises(AuditError, match="positive"):
        design_recheck(audit_dir, labels, 0)
    with pytest.raises(AuditError, match="not real items in the audit design key"):
        unknown = labels.copy()
        unknown.loc[0, "trace_id"] = "ghost#0"
        design_recheck(audit_dir, unknown, 5)

    # Seeded check items are not real audit traces and cannot be rechecked.
    seeds = pd.DataFrame(
        {
            "problem": ["p1", "p2"],
            "response": ["r1", "r2"],
            "gold": [1, 0],
        }
    )
    with_seeds = design_audit(
        corpus, 20, allocation="proportional", seed=5, seed_items=seeds, n_seeds=2
    )
    seed_dir = tmp_path / "seeded"
    write_design(with_seeds, seed_dir)
    seed_ids = with_seeds.key.loc[with_seeds.key["is_seed"] == 1, "trace_id"].astype(str)
    bad = pd.concat(
        [
            labels.iloc[:5],
            pd.DataFrame({"trace_id": [seed_ids.iloc[0]], "gold": [1]}),
        ],
        ignore_index=True,
    )
    with pytest.raises(AuditError, match="seeded check items"):
        design_recheck(seed_dir, bad, 5)
    with pytest.raises(AuditError, match="not found"):
        design_recheck(tmp_path / "missing", labels, 5)


def test_recheck_bounds_adjust_counts_bounds_and_certificate(audited_design):
    corpus, labels, _original, _audit_dir = audited_design
    counts = audit_counts(corpus, labels)
    # Recheck 10 labels in each stratum and introduce one mismatch in each.
    recheck_parts = []
    for stratum_index, m in ((0, 10), (1, 10)):
        s_audit = labels.loc[
            labels["trace_id"].astype(str).isin(
                corpus.accepted.loc[
                    (corpus.accepted["S"] == stratum_index + 1)
                    & (corpus.accepted["K"] == 2),
                    "trace_id",
                ].astype(str)
            )
        ].iloc[:m]
        part = s_audit.copy()
        part.loc[part.index[0], "gold"] = 1 - int(part.loc[part.index[0], "gold"])
        recheck_parts.append(part)
    recheck_labels = pd.concat(recheck_parts, ignore_index=True)

    share = 0.4
    delta = 0.1
    bounds = recheck_bounds(
        corpus, counts, labels, recheck_labels, delta=delta, share=share
    )
    alphas = simultaneous_alphas(2, delta * share, "bonferroni")
    assert np.allclose(bounds.recheck_alpha, alphas)
    assert np.allclose(bounds.audit_alpha, simultaneous_alphas(2, delta * (1 - share)))
    assert list(bounds.n_rechecked) == [10, 10]
    assert list(bounds.n_mismatches) == [1, 1]
    for i, n_i in enumerate((20, 100)):
        u_count = int(
            round(
                float(hypergeom_upper(1, 10, n_i, float(bounds.recheck_alpha[i])))
                * n_i
            )
        )
        assert bounds.max_mislabels[i] == u_count
        assert bounds.x_adjusted[i] == min(n_i, int(counts.x[i]) + u_count)
        assert bounds.upper[i] == pytest.approx(
            hypergeom_upper(
                int(bounds.x_adjusted[i]), n_i, int(counts.weights[i]), float(bounds.audit_alpha[i])
            )
        )

    result = run_oneshot(
        corpus,
        labels,
        budget=0.99,
        delta=delta,
        recheck_labels=recheck_labels,
        recheck_share=share,
    )
    cert = result.certificate
    assert cert["method"] == "oneshot_cp"
    assert cert["parameters"]["recheck_share"] == share
    block = cert["recheck"]
    assert block["labels_digest"] == labels_digest(recheck_labels)
    assert block["n_labels"] == 20 and block["n_mismatches"] == 2
    assert block["alpha_share"] == share
    assert block["delta_audit"] == pytest.approx(delta * (1 - share))
    assert block["delta_recheck"] == pytest.approx(delta * share)
    assert [s["max_mislabels"] for s in block["strata"]] == list(bounds.max_mislabels)
    assert [s["n_wrong_adjusted"] for s in block["strata"]] == list(bounds.x_adjusted)
    assert [s["upper_bound_after"] for s in block["strata"]] == pytest.approx(list(bounds.upper))
    for row in cert["strata"]:
        assert row["n_rechecked"] == 10
        assert row["n_mismatches"] == 1
        assert row["upper_bound"] == pytest.approx(
            hypergeom_upper(
                row["n_wrong_adjusted"],
                row["n_audited"],
                row["weight"],
                row["alpha"],
            )
        )
    assert any("label disagreement" in w for w in cert["warnings"])
    assert "rechecking 20 of 120 audit labels (2 disagreement(s))" in cert["guarantee"]["statement"]
    md = certificate_markdown(cert)
    assert "## Recheck" in md and "Max mislabels" in md and "Bound after" in md
    assert "Recheck: 20 labels rechecked, 2 disagreed" in md

    verification = verify_certificate(
        cert, corpus, labels, keep=result.keep, recheck_labels=recheck_labels
    )
    assert verification.ok, verification.problems
    assert any("2 mismatch(es) among 20 rechecked labels" in n for n in verification.notes)

    # Rechecking every audit label in a stratum makes the mislabel bound exact.
    every_s2 = labels.loc[
        labels["trace_id"].astype(str).isin(
            corpus.accepted.loc[corpus.accepted["S"] == 2, "trace_id"].astype(str)
        )
    ].copy()
    every_s2.loc[every_s2.index[:3], "gold"] = 1 - every_s2.loc[every_s2.index[:3], "gold"]
    exact = recheck_bounds(
        corpus, counts, labels, every_s2.iloc[:100], delta=delta, share=0.5
    )
    assert exact.max_mislabels[1] == 3
    assert exact.x_adjusted[1] == int(counts.x[1]) + 3


def test_recheck_composes_with_judge_screening(big_corpus):
    from assay import screen_corpus

    corpus = big_corpus
    clean_counts = {"K=2,S=1": 10, "K=2,S=2": 90}
    seen = {name: 0 for name in clean_counts}
    rows = []
    accepted = corpus.accepted.sort_values(["K", "S", "trace_id"])
    for tid, k, s in zip(
        accepted["trace_id"].astype(str), accepted["K"].astype(int), accepted["S"].astype(int)
    ):
        name = f"K={k},S={s}"
        clean = seen[name] < clean_counts[name]
        if clean:
            seen[name] += 1
        rows.append({"trace_id": tid, "judge_label": 1 if clean else 0})
    judge = pd.DataFrame(rows)
    screen = screen_corpus(corpus, judge)

    labels = labels_for(corpus, {(None, 2, 1): 2, (None, 2, 2): 2})
    labels = labels.loc[labels["trace_id"].astype(str).isin(screen.clean_ids)].reset_index(
        drop=True
    )
    by_stratum = {
        s: set(
            corpus.accepted.loc[corpus.accepted["S"] == s, "trace_id"].astype(str)
        )
        for s in (1, 2)
    }
    parts = []
    for s in (1, 2):
        part = labels.loc[labels["trace_id"].astype(str).isin(by_stratum[s])].iloc[:8].copy()
        part.loc[part.index[0], "gold"] = 1 - int(part.loc[part.index[0], "gold"])
        parts.append(part)
    recheck = pd.concat(parts, ignore_index=True)

    result = run_oneshot(
        corpus,
        labels,
        budget=0.99,
        delta=0.1,
        judge_labels=screen,
        recheck_labels=recheck,
    )
    cert = result.certificate
    assert "screening" in cert and "recheck" in cert
    assert all(row["n_rechecked"] == 8 for row in cert["strata"])
    assert cert["certified"] is True
    statement = cert["guarantee"]["statement"]
    assert "judge labels" in statement and "rechecking 16" in statement
    verification = verify_certificate(
        cert,
        corpus,
        labels,
        keep=result.keep,
        judge_labels=screen,
        recheck_labels=recheck,
    )
    assert verification.ok, verification.problems


def test_recheck_missing_stratum_and_no_recheck_behavior(audited_design):
    corpus, labels, _original, _audit_dir = audited_design
    s2_only = labels.loc[
        labels["trace_id"].astype(str).isin(
            corpus.accepted.loc[corpus.accepted["S"] == 2, "trace_id"].astype(str)
        )
    ].iloc[:20].copy()

    result = run_oneshot(
        corpus, labels, budget=0.99, delta=0.1, recheck_labels=s2_only
    )
    cert = result.certificate
    s1, s2 = cert["strata"]
    assert s1["n_rechecked"] == 0
    assert s1["max_mislabels"] == s1["n_audited"]
    assert s1["upper_bound"] == 1.0
    assert s2["n_rechecked"] == 20
    assert any("No recheck labels in: K=2,S=1" in w for w in cert["warnings"])
    assert verify_certificate(cert, corpus, labels, recheck_labels=s2_only).ok

    # A completely rechecked stratum with zero mismatches keeps a finite bound.
    all_s2 = labels.loc[
        labels["trace_id"].astype(str).isin(
            corpus.accepted.loc[corpus.accepted["S"] == 2, "trace_id"].astype(str)
        )
    ].reset_index(drop=True)
    exact_clean = run_oneshot(
        corpus, labels, budget=0.99, delta=0.1, recheck_labels=all_s2
    )
    rows = {row["stratum"]: row for row in exact_clean.certificate["recheck"]["strata"]}
    assert rows["K=2,S=2"]["max_mislabels"] == 0
    assert rows["K=2,S=2"]["n_wrong_adjusted"] == 2


def test_recheck_can_block_certification_that_assumed_gold_labels(audited_design):
    corpus, labels, _original, _audit_dir = audited_design
    plain = run_oneshot(corpus, labels, budget=0.03, delta=0.1)
    assert plain.certificate["certified"] is True
    assert plain.certificate["decision"]["retained_names"] == ["K=2,S=2"]

    s2_ids = corpus.accepted.loc[corpus.accepted["S"] == 2, "trace_id"].astype(str)
    recheck = labels.loc[labels["trace_id"].astype(str).isin(s2_ids)].iloc[:20].copy()
    recheck.loc[recheck.index[0], "gold"] = 1 - int(recheck.loc[recheck.index[0], "gold"])
    widened = run_oneshot(
        corpus, labels, budget=0.03, delta=0.1, recheck_labels=recheck, recheck_share=0.5
    )
    assert widened.certificate["certified"] is False
    assert widened.keep is None
    assert widened.certificate["decision"]["risk_upper_bound"] is None or (
        widened.certificate["decision"]["risk_upper_bound"] > 0.03
    ) or widened.certificate["decision"]["rule"] != {"type": "threshold", "min_s": 2}
    assert verify_certificate(
        widened.certificate, corpus, labels, recheck_labels=recheck
    ).ok


def test_recheck_validation_errors_and_tampering(audited_design):
    corpus, labels, _original, _audit_dir = audited_design
    recheck = labels.iloc[:20].copy()
    recheck.loc[recheck.index[0], "gold"] = 1 - int(recheck.loc[recheck.index[0], "gold"])
    result = run_oneshot(corpus, labels, budget=0.99, delta=0.1, recheck_labels=recheck)
    cert = result.certificate

    with pytest.raises(ValueError, match="only supported"):
        run_oneshot(
            corpus, labels, budget=0.99, delta=0.1, method="plugin", recheck_labels=recheck
        )
    for bad_share in (0.0, 1.0, -0.2, float("nan")):
        with pytest.raises(ValueError, match="recheck_share"):
            run_oneshot(
                corpus,
                labels,
                budget=0.99,
                delta=0.1,
                recheck_labels=recheck,
                recheck_share=bad_share,
            )
    with pytest.raises(AuditError, match="repeats trace ids"):
        dupe = pd.concat([recheck, recheck.iloc[:1]], ignore_index=True)
        run_oneshot(corpus, labels, budget=0.99, delta=0.1, recheck_labels=dupe)
    with pytest.raises(ValueError, match="not in the audit labels"):
        ghost = recheck.copy()
        ghost.loc[0, "trace_id"] = "ghost#0"
        run_oneshot(corpus, labels, budget=0.99, delta=0.1, recheck_labels=ghost)
    with pytest.raises(AuditError, match="must have trace_id and gold"):
        run_oneshot(
            corpus, labels, budget=0.99, delta=0.1, recheck_labels=pd.DataFrame({"x": [1]})
        )
    with pytest.raises(ValueError, match="recheck"):
        run_oneshot(
            corpus, labels, budget=0.99, delta=0.1, recheck_labels=recheck, recheck_share=2.0
        )

    v = verify_certificate(cert, corpus, labels)
    assert not v.ok and any("recheck_labels" in p for p in v.problems)
    v = verify_certificate(cert, corpus, labels, recheck_labels=recheck.iloc[:-1])
    assert not v.ok and any("recheck_labels" in p for p in v.problems)

    plain = run_oneshot(corpus, labels, budget=0.99, delta=0.1)
    v = verify_certificate(plain.certificate, corpus, labels, recheck_labels=recheck)
    assert not v.ok and any("no recheck block" in p for p in v.problems)

    altered = recheck.copy()
    altered.loc[altered.index[0], "gold"] = 1 - int(altered.loc[altered.index[0], "gold"])
    v = verify_certificate(cert, corpus, labels, recheck_labels=altered)
    assert not v.ok and any("recheck labels file does not match" in p for p in v.problems)

    def bad(mutator):
        tampered = copy.deepcopy(cert)
        mutator(tampered)
        return verify_certificate(tampered, corpus, labels, recheck_labels=recheck)

    assert not bad(lambda c: c["recheck"].__setitem__("n_mismatches", 0)).ok
    assert not bad(lambda c: c["recheck"]["strata"][0].__setitem__("max_mislabels", 0)).ok
    assert not bad(lambda c: c["recheck"].__setitem__("alpha_share", 0.9)).ok
    assert not bad(lambda c: c["recheck"].__setitem__("extra", 1)).ok
    assert not bad(lambda c: c["parameters"].__setitem__("recheck_share", 0.2)).ok
    assert not bad(lambda c: c["strata"][0].__setitem__("n_wrong_adjusted", 0)).ok
    assert not bad(lambda c: c.pop("recheck")).ok

    plugin_like = copy.deepcopy(cert)
    plugin_like["method"] = "plugin"
    v = verify_certificate(plugin_like, corpus, labels, recheck_labels=recheck)
    assert not v.ok and any("only oneshot_cp" in p for p in v.problems)


def _members(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _rewrite(src, dst, name, data, *, update_manifest=False):
    members = _members(src)
    members[name] = data
    if update_manifest:
        manifest = json.loads(members["manifest.json"])
        manifest["files"][name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        members["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, value in members.items():
            archive.writestr(key, value)


def test_recheck_proof_pack_roundtrip_and_failures(audited_design, tmp_path):
    corpus, labels, _original, _audit_dir = audited_design
    recheck = labels.iloc[:20].copy()
    recheck.loc[recheck.index[0], "gold"] = 1 - int(recheck.loc[recheck.index[0], "gold"])
    result = run_oneshot(corpus, labels, budget=0.99, delta=0.1, recheck_labels=recheck)
    proof = write_proof_pack(
        tmp_path / "recheck.assay",
        result.certificate,
        corpus,
        labels,
        keep=result.keep,
        recheck_labels=recheck,
    )
    members = _members(proof)
    assert "recheck_labels.csv" in members
    contents = read_proof_pack(proof)
    assert contents.recheck_labels is not None
    assert contents.recheck_labels["trace_id"].tolist() == recheck["trace_id"].tolist()
    check = verify_proof_pack(proof)
    assert check.ok, check.problems
    assert any("Label-error recheck" in n for n in check.notes)

    missing = write_proof_pack(
        tmp_path / "missing.assay", result.certificate, corpus, labels, keep=result.keep
    )
    check = verify_proof_pack(missing)
    assert not check.ok and any("missing recheck_labels.csv" in p for p in check.problems)

    plain = run_oneshot(corpus, labels, budget=0.99, delta=0.1)
    extra = write_proof_pack(
        tmp_path / "extra.assay",
        plain.certificate,
        corpus,
        labels,
        keep=plain.keep,
        recheck_labels=recheck,
    )
    check = verify_proof_pack(extra)
    assert not check.ok and any("recheck block" in p for p in check.problems)

    altered = recheck.copy()
    altered.loc[altered.index[0], "gold"] = 1 - int(altered.loc[altered.index[0], "gold"])
    tampered = tmp_path / "tampered.assay"
    _rewrite(
        proof,
        tampered,
        "recheck_labels.csv",
        altered.to_csv(index=False).encode("utf-8"),
        update_manifest=True,
    )
    check = verify_proof_pack(tampered)
    assert not check.ok and any("recheck" in p.lower() for p in check.problems)
    assert "recheck_labels.csv" in contents.files


def test_recheck_cli_roundtrip_and_errors(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(corpus_path, index=False)

    design_dir = tmp_path / "audit"
    assert main(["design", str(corpus_path), "--n", "13", "--seed", "3", "--out", str(design_dir)]) == 0
    capsys.readouterr()
    sheet = pd.read_csv(design_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    labels_from_rater = pd.DataFrame(
        {"trace_id": sheet["trace_id"], "rater_label": [str(1) for _ in range(len(sheet))]}
    )
    rater_a = tmp_path / "rater_a.csv"
    labels_from_rater.to_csv(rater_a, index=False)
    labels_path = tmp_path / "labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(design_dir / "key.csv"),
                "--rater-a",
                str(rater_a),
                "--out",
                str(labels_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    recheck_dir = tmp_path / "recheck"
    assert (
        main(
            [
                "recheck",
                "--design",
                str(design_dir),
                "--labels",
                str(labels_path),
                "--n",
                "6",
                "--seed",
                "4",
                "--out",
                str(recheck_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Wrote 6 recheck labels" in out and "Keep key.csv private" in out
    recheck_meta = json.loads((recheck_dir / "design.json").read_text(encoding="utf-8"))
    assert recheck_meta["stage"] == "recheck" and recheck_meta["n_sampled"] == 6
    rsheet = pd.read_csv(recheck_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    rfilled = pd.DataFrame({"trace_id": rsheet["trace_id"]})
    rfilled["rater_label"] = [
        "0" if i == 0 else "1" for i in range(len(rsheet))
    ]
    rfilled_path = tmp_path / "rater_recheck.csv"
    rfilled.to_csv(rfilled_path, index=False)
    recheck_labels_path = tmp_path / "recheck_labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(recheck_dir / "key.csv"),
                "--rater-a",
                str(rfilled_path),
                "--out",
                str(recheck_labels_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    cert_dir = tmp_path / "cert"
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--recheck-labels",
                str(recheck_labels_path),
                "--recheck-share",
                "0.5",
                "--budget",
                "0.99",
                "--out",
                str(cert_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "## Recheck" in out and "Recheck: 6 labels rechecked" in out
    cert = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["recheck"]["n_labels"] == 6
    assert cert["recheck"]["n_mismatches"] >= 1
    assert "recheck_labels.csv" in _members(cert_dir / "proof.assay")

    assert (
        main(
            [
                "verify",
                str(cert_dir / "certificate.json"),
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--recheck-labels",
                str(recheck_labels_path),
                "--keep",
                str(cert_dir / "keep.csv"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "VALID" in out and "Label-error recheck" in out
    assert main(["verify", str(cert_dir / "proof.assay")]) == 0
    assert "VALID" in capsys.readouterr().out
    assert (
        main(
            [
                "verify",
                str(cert_dir / "certificate.json"),
                str(corpus_path),
                "--labels",
                str(labels_path),
            ]
        )
        == 1
    )
    assert "INVALID" in capsys.readouterr().out

    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--recheck-labels",
                str(recheck_labels_path),
                "--method",
                "plugin",
                "--budget",
                "0.99",
                "--out",
                str(tmp_path / "bad"),
            ]
        )
        == 2
    )
    assert "only supported with --method certified or --method sequential" in capsys.readouterr().err
    assert (
        main(
            [
                "recheck",
                "--design",
                str(design_dir),
                "--labels",
                str(labels_path),
                "--n",
                "0",
                "--out",
                str(tmp_path / "bad_recheck"),
            ]
        )
        == 2
    )
    assert "positive" in capsys.readouterr().err


def test_recheck_bound_covers_true_rate_under_label_errors():
    """Monte Carlo check of the combined audit and label-error guarantee."""
    prompts = {f"p{i:03d}": [True] for i in range(80)}
    corpus = build_corpus(traces_from_prompts(prompts))
    ids = sorted(corpus.accepted["trace_id"].astype(str).tolist())
    true_gold = {tid: (0 if i < 16 else 1) for i, tid in enumerate(ids)}
    noisy_gold = dict(true_gold)
    for tid in ids[:5]:
        noisy_gold[tid] = 1
    for tid in ids[16:21]:
        noisy_gold[tid] = 0
    true_rate = 16 / 80
    reps = 500
    violations = 0
    certified_violations = 0
    for rep in range(reps):
        rng = np.random.default_rng(10_000 + rep)
        audit_idx = rng.choice(len(ids), size=30, replace=False)
        audit_ids = [ids[int(i)] for i in audit_idx]
        audit_labels = pd.DataFrame(
            {"trace_id": audit_ids, "gold": [noisy_gold[tid] for tid in audit_ids]}
        )
        recheck_idx = rng.choice(30, size=15, replace=False)
        recheck_labels = pd.DataFrame(
            {
                "trace_id": [audit_ids[int(i)] for i in recheck_idx],
                "gold": [true_gold[audit_ids[int(i)]] for i in recheck_idx],
            }
        )
        counts = audit_counts(corpus, audit_labels)
        bounds = recheck_bounds(
            corpus, counts, audit_labels, recheck_labels, delta=0.1, share=0.5
        )
        if bounds.upper[0] < true_rate - 1e-12:
            violations += 1
        result = run_oneshot(
            corpus,
            audit_labels,
            budget=0.999,
            delta=0.1,
            recheck_labels=recheck_labels,
            recheck_share=0.5,
        )
        if result.certificate["certified"]:
            bound = result.certificate["decision"]["risk_upper_bound"]
            if bound is not None and bound < true_rate - 1e-12:
                certified_violations += 1
    # Nominal failure probability is delta = 0.1; allow Monte Carlo slack.
    assert violations <= 0.17 * reps
    assert certified_violations <= violations
