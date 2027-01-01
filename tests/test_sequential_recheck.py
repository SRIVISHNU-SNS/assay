import copy
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from assay.audit import AuditError, labels_digest
from assay.certificate import certificate_markdown, run_sequential, verify_certificate
from assay.cli import main
from assay.corpus import build_corpus
from assay.proof import read_proof_pack, verify_proof_pack, write_proof_pack
from assay.recheck import recheck_look_counts
from assay.stats import hypergeom_upper, simultaneous_alphas
from conftest import traces_from_prompts, two_strata_prompts


def _stratum_ids(corpus):
    acc = corpus.accepted.copy()
    return {
        s: sorted(acc.loc[acc["S"].astype(int) == s, "trace_id"].astype(str))
        for s in sorted(acc["S"].astype(int).unique())
    }


def _labels_by_look(corpus, wrong_look1=(1, 1), wrong_look2=(1, 0), n=10):
    ids = _stratum_ids(corpus)
    rows = []
    for j, s in enumerate((1, 2)):
        for i, tid in enumerate(ids[s][:n]):
            rows.append({"trace_id": tid, "gold": 0 if i < wrong_look1[j] else 1, "look": 1})
        for i, tid in enumerate(ids[s][n : 2 * n]):
            rows.append({"trace_id": tid, "gold": 0 if i < wrong_look2[j] else 1, "look": 2})
    return pd.DataFrame(rows)


def _recheck_from_labels(labels, corpus, selections):
    ids = _stratum_ids(corpus)
    parts = []
    for s, (look1_count, look2_count, flip1, flip2) in selections.items():
        stratum_ids = set(ids[s])
        part = labels.loc[labels["trace_id"].astype(str).isin(stratum_ids)].copy()
        look1 = part.loc[part["look"] == 1].head(look1_count).copy()
        look2 = part.loc[part["look"] == 2].head(look2_count).copy()
        if flip1 and len(look1):
            look1.loc[look1.index[0], "gold"] = 1 - int(look1.loc[look1.index[0], "gold"])
        if flip2 and len(look2):
            look2.loc[look2.index[0], "gold"] = 1 - int(look2.loc[look2.index[0], "gold"])
        parts.extend([look1, look2])
    out = pd.concat(parts, ignore_index=True)
    return out[["trace_id", "gold"]]


def _check_look_bounds(cert, corpus, labels, recheck, *, delta, share, looks=2):
    audit_alpha = simultaneous_alphas(2, delta * (1.0 - share) / looks, "bonferroni")
    recheck_alpha = simultaneous_alphas(2, delta * share / looks, "bonferroni")
    weights = [20.0, 100.0]
    ids = _stratum_ids(corpus)
    for k, entry in enumerate(cert["sequential"]["history"], start=1):
        cum = labels.loc[labels["look"] <= k]
        cum_ids = set(cum["trace_id"].astype(str))
        recheck_rows = {row["stratum"]: row for row in entry["recheck_strata"]}
        total_rechecked = 0
        total_mismatches = 0
        for i, s in enumerate((1, 2)):
            stratum_ids = set(ids[s])
            n_i = int(cum["trace_id"].astype(str).isin(stratum_ids).sum())
            x_i = int(
                (cum.loc[cum["trace_id"].astype(str).isin(stratum_ids), "gold"].astype(int) == 0).sum()
            )
            audit_gold = dict(zip(cum["trace_id"].astype(str), cum["gold"].astype(int)))
            rpart = recheck.loc[
                recheck["trace_id"].astype(str).isin(stratum_ids & cum_ids)
            ]
            m_i = len(rpart)
            d_i = sum(
                int(g) != audit_gold[str(t)] for t, g in zip(rpart["trace_id"], rpart["gold"])
            )
            total_rechecked += m_i
            total_mismatches += d_i
            row = recheck_rows[f"K=2,S={s}"]
            assert row["n_audited"] == n_i
            assert row["n_wrong_before"] == x_i
            assert row["n_rechecked"] == m_i
            assert row["n_mismatches"] == d_i
            assert row["alpha_audit"] == pytest.approx(float(audit_alpha[i]))
            assert row["alpha_recheck"] == pytest.approx(float(recheck_alpha[i]))
            base = float(hypergeom_upper(x_i, n_i, weights[i], audit_alpha[i]))
            assert row["upper_bound_before"] == pytest.approx(base)
            if m_i == 0:
                u_count = n_i
                x_adj = n_i
                upper = 1.0
            else:
                u_count = int(
                    round(
                        float(hypergeom_upper(d_i, m_i, n_i, float(recheck_alpha[i])))
                        * n_i
                    )
                )
                u_count = max(0, min(n_i, u_count))
                x_adj = min(n_i, x_i + u_count)
                upper = (
                    1.0
                    if x_adj >= n_i
                    else float(hypergeom_upper(x_adj, n_i, weights[i], float(audit_alpha[i])))
                )
            assert row["max_mislabels"] == u_count
            assert row["n_wrong_adjusted"] == x_adj
            assert row["upper_bound_after"] == pytest.approx(upper)
        assert entry["n_rechecked"] == total_rechecked
        assert entry["n_mismatches"] == total_mismatches


def test_sequential_recheck_look_counts_and_bounds(big_corpus):
    labels = _labels_by_look(big_corpus)
    recheck = _recheck_from_labels(
        labels,
        big_corpus,
        {1: (4, 4, True, True), 2: (2, 2, False, True)},
    )
    counts = recheck_look_counts(
        big_corpus,
        labels,
        recheck,
        looks=2,
        look_array=labels["look"].to_numpy(),
    )
    assert counts.n_rechecked.tolist() == [[4, 2], [8, 4]]
    assert counts.n_mismatches.tolist() == [[1, 0], [2, 1]]
    assert counts.total_rechecked == 12
    assert counts.total_mismatches == 3

    delta = 0.1
    share = 0.4
    result = run_sequential(
        big_corpus,
        labels,
        looks=2,
        budget=0.0001,
        delta=delta,
        recheck_labels=recheck,
        recheck_share=share,
    )
    cert = result.certificate
    assert cert["method"] == "sequential_cp"
    assert cert["certified"] is False
    assert cert["parameters"]["recheck_share"] == share
    assert len(cert["sequential"]["history"]) == 2
    assert cert["sequential"]["stopping_look"] is None
    _check_look_bounds(cert, big_corpus, labels, recheck, delta=delta, share=share)

    block = cert["recheck"]
    assert block["labels_digest"] == labels_digest(recheck)
    assert block["n_labels"] == 12
    assert block["n_mismatches"] == 3
    assert block["alpha_share"] == share
    assert block["delta_audit"] == pytest.approx(delta * (1 - share))
    assert block["delta_recheck"] == pytest.approx(delta * share)
    assert block["strata"] == cert["sequential"]["history"][-1]["recheck_strata"]
    final_recheck_rows = {
        row["stratum"]: row for row in cert["sequential"]["history"][-1]["recheck_strata"]
    }
    for row in cert["strata"]:
        assert row["n_rechecked"] in (8, 4)
        assert row["upper_bound"] == pytest.approx(
            final_recheck_rows[row["stratum"]]["upper_bound_after"]
        )

    md = certificate_markdown(cert)
    assert "## Recheck" in md
    assert "per-look counts appear in the look history" in md
    assert "## Sequential looks" in md
    assert "Rechecked" in md and "Mismatches" in md

    verification = verify_certificate(
        cert, big_corpus, labels, recheck_labels=recheck
    )
    assert verification.ok, verification.problems
    assert any("3 mismatch(es) among 12 rechecked labels" in n for n in verification.notes)


def test_sequential_recheck_stops_early_and_tracks_cumulative_history(big_corpus):
    labels = _labels_by_look(big_corpus, wrong_look1=(0, 0), wrong_look2=(0, 0))
    ids = _stratum_ids(big_corpus)
    look1_recheck = labels.loc[labels["look"] == 1].copy()
    look2_row = labels.loc[labels["trace_id"].astype(str) == ids[1][10]].iloc[[0]].copy()
    look2_row.loc[look2_row.index[0], "gold"] = 0
    recheck = pd.concat([look1_recheck, look2_row], ignore_index=True)[["trace_id", "gold"]]

    result = run_sequential(
        big_corpus,
        labels,
        looks=2,
        budget=0.5,
        delta=0.1,
        recheck_labels=recheck,
        recheck_share=0.5,
    )
    cert = result.certificate
    assert cert["certified"] is True
    assert cert["sequential"]["stopping_look"] == 1
    assert len(cert["sequential"]["history"]) == 1
    entry = cert["sequential"]["history"][0]
    assert entry["n_rechecked"] == 20
    assert entry["n_mismatches"] == 0
    assert cert["recheck"]["n_labels"] == 21
    assert cert["recheck"]["n_mismatches"] == 1
    assert all(row["n_rechecked"] == 10 for row in cert["recheck"]["strata"])
    assert all(row["max_mislabels"] == 0 for row in cert["recheck"]["strata"])
    expected_bound = sum(
        row["weight"] * row["upper_bound"] for row in cert["strata"]
    ) / sum(row["weight"] for row in cert["strata"])
    assert cert["guarantee"]["risk_bound"] == pytest.approx(expected_bound)
    assert "rechecking 20 of 20 audit labels (0 disagreement(s))" in cert["guarantee"]["statement"]
    assert any("Recheck labels for later looks were not used." in w for w in cert["warnings"])

    check = verify_certificate(cert, big_corpus, labels, keep=result.keep, recheck_labels=recheck)
    assert check.ok, check.problems


def test_sequential_recheck_composes_with_judge_screening(big_corpus):
    labels = _labels_by_look(big_corpus)
    recheck = _recheck_from_labels(labels, big_corpus, {1: (4, 4, True, False), 2: (2, 2, False, True)})
    judge = pd.DataFrame(
        {"trace_id": big_corpus.accepted["trace_id"].astype(str), "judge_label": "1"}
    )
    result = run_sequential(
        big_corpus,
        labels,
        looks=2,
        budget=0.0001,
        delta=0.1,
        judge_labels=judge,
        recheck_labels=recheck,
        recheck_share=0.5,
    )
    cert = result.certificate
    assert "screening" in cert and "recheck" in cert
    _check_look_bounds(cert, big_corpus, labels, recheck, delta=0.1, share=0.5)
    check = verify_certificate(
        cert,
        big_corpus,
        labels,
        judge_labels=judge,
        recheck_labels=recheck,
    )
    assert check.ok, check.problems


def test_sequential_recheck_validation_and_tampering(big_corpus):
    labels = _labels_by_look(big_corpus, wrong_look1=(0, 0), wrong_look2=(0, 0))
    recheck = labels.loc[labels["look"] == 1].copy()[["trace_id", "gold"]]
    result = run_sequential(
        big_corpus,
        labels,
        looks=2,
        budget=0.5,
        delta=0.1,
        recheck_labels=recheck,
    )
    cert = result.certificate

    for bad_share in (0.0, 1.0, -0.2, float("nan")):
        with pytest.raises(ValueError, match="recheck_share"):
            run_sequential(
                big_corpus,
                labels,
                looks=2,
                budget=0.5,
                delta=0.1,
                recheck_labels=recheck,
                recheck_share=bad_share,
            )
    with pytest.raises(AuditError, match="repeats trace ids"):
        dupe = pd.concat([recheck, recheck.iloc[:1]], ignore_index=True)
        run_sequential(
            big_corpus, labels, looks=2, budget=0.5, delta=0.1, recheck_labels=dupe
        )
    ghost = recheck.copy()
    ghost.loc[0, "trace_id"] = "ghost#0"
    with pytest.raises(ValueError, match="not in the audit labels"):
        run_sequential(
            big_corpus, labels, looks=2, budget=0.5, delta=0.1, recheck_labels=ghost
        )
    with pytest.raises(AuditError, match="must have trace_id and gold"):
        run_sequential(
            big_corpus,
            labels,
            looks=2,
            budget=0.5,
            delta=0.1,
            recheck_labels=pd.DataFrame({"x": [1]}),
        )

    v = verify_certificate(cert, big_corpus, labels)
    assert not v.ok and any("recheck_labels" in p for p in v.problems)
    v = verify_certificate(cert, big_corpus, labels, recheck_labels=recheck.iloc[:-1])
    assert not v.ok and any("recheck_labels" in p for p in v.problems)

    plain = run_sequential(big_corpus, labels, looks=2, budget=0.5, delta=0.1)
    v = verify_certificate(plain.certificate, big_corpus, labels, recheck_labels=recheck)
    assert not v.ok and any("no recheck block" in p for p in v.problems)

    altered = recheck.copy()
    altered.loc[altered.index[0], "gold"] = 1 - int(altered.loc[altered.index[0], "gold"])
    v = verify_certificate(cert, big_corpus, labels, recheck_labels=altered)
    assert not v.ok and any("recheck labels file does not match" in p for p in v.problems)

    def bad(mutator):
        tampered = copy.deepcopy(cert)
        mutator(tampered)
        return verify_certificate(tampered, big_corpus, labels, recheck_labels=recheck)

    assert not bad(lambda c: c["recheck"].__setitem__("n_mismatches", 4)).ok
    assert not bad(lambda c: c["recheck"]["strata"][0].__setitem__("max_mislabels", 7)).ok
    assert not bad(lambda c: c["sequential"]["history"][0].__setitem__("n_rechecked", 0)).ok
    assert not bad(
        lambda c: c["sequential"]["history"][0]["recheck_strata"][0].__setitem__(
            "n_wrong_adjusted", 5
        )
    ).ok
    assert not bad(lambda c: c["parameters"].__setitem__("recheck_share", 0.2)).ok
    assert not bad(lambda c: c["strata"][0].__setitem__("n_rechecked", 0)).ok
    assert not bad(lambda c: c.pop("recheck")).ok

    plugin_like = copy.deepcopy(cert)
    plugin_like["method"] = "plugin"
    v = verify_certificate(plugin_like, big_corpus, labels, recheck_labels=recheck)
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


def test_sequential_recheck_proof_pack_roundtrip(big_corpus, tmp_path):
    labels = _labels_by_look(big_corpus, wrong_look1=(0, 0), wrong_look2=(0, 0))
    recheck = labels.loc[labels["look"] == 1].copy()[["trace_id", "gold"]]
    result = run_sequential(
        big_corpus,
        labels,
        looks=2,
        budget=0.5,
        delta=0.1,
        recheck_labels=recheck,
    )
    proof = write_proof_pack(
        tmp_path / "sequential.assay",
        result.certificate,
        big_corpus,
        labels,
        keep=result.keep,
        recheck_labels=recheck,
    )
    assert "recheck_labels.csv" in _members(proof)
    contents = read_proof_pack(proof)
    assert contents.recheck_labels is not None
    check = verify_proof_pack(proof)
    assert check.ok, check.problems
    assert any("Label-error recheck" in n for n in check.notes)

    missing = write_proof_pack(
        tmp_path / "missing.assay",
        result.certificate,
        big_corpus,
        labels,
        keep=result.keep,
    )
    check = verify_proof_pack(missing)
    assert not check.ok and any("missing recheck_labels.csv" in p for p in check.problems)

    plain = run_sequential(big_corpus, labels, looks=2, budget=0.5, delta=0.1)
    extra = write_proof_pack(
        tmp_path / "extra.assay",
        plain.certificate,
        big_corpus,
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


def test_sequential_recheck_cli_roundtrip(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    prompts = two_strata_prompts(10, 5)
    traces_from_prompts(prompts).to_csv(corpus_path, index=False)

    design_dir = tmp_path / "audit"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "8",
                "--looks",
                "2",
                "--seed",
                "3",
                "--out",
                str(design_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    sheet = pd.read_csv(design_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    rater = pd.DataFrame({"trace_id": sheet["trace_id"], "rater_label": "1"})
    rater_path = tmp_path / "rater.csv"
    rater.to_csv(rater_path, index=False)
    labels_path = tmp_path / "labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(design_dir / "key.csv"),
                "--rater-a",
                str(rater_path),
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
                "8",
                "--seed",
                "4",
                "--out",
                str(recheck_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    rsheet = pd.read_csv(recheck_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    rfilled = pd.DataFrame({"trace_id": rsheet["trace_id"], "rater_label": "1"})
    rfilled_path = tmp_path / "rater_recheck.csv"
    rfilled.to_csv(rfilled_path, index=False)
    recheck_path = tmp_path / "recheck_labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(recheck_dir / "key.csv"),
                "--rater-a",
                str(rfilled_path),
                "--out",
                str(recheck_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert "look" not in pd.read_csv(recheck_path).columns

    cert_dir = tmp_path / "cert"
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--method",
                "sequential",
                "--recheck-labels",
                str(recheck_path),
                "--recheck-share",
                "0.4",
                "--budget",
                "0.5",
                "--out",
                str(cert_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "## Recheck" in out and "## Sequential looks" in out
    cert = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["method"] == "sequential_cp"
    assert cert["parameters"]["recheck_share"] == 0.4
    assert cert["certified"] is True
    assert cert["sequential"]["stopping_look"] == 2
    assert cert["recheck"]["n_labels"] == 8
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
                str(recheck_path),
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
                "--method",
                "plugin",
                "--recheck-labels",
                str(recheck_path),
                "--budget",
                "0.5",
                "--out",
                str(tmp_path / "bad_plugin"),
            ]
        )
        == 2
    )
    assert "certified or --method sequential" in capsys.readouterr().err
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--method",
                "twostage",
                "--recheck-labels",
                str(recheck_path),
                "--out",
                str(tmp_path / "bad_twostage"),
            ]
        )
        == 2
    )
    assert "certified or --method sequential" in capsys.readouterr().err


def test_sequential_recheck_bound_covers_true_rate_under_label_errors():
    prompts = {f"p{i:03d}": [True] for i in range(100)}
    corpus = build_corpus(traces_from_prompts(prompts))
    ids = sorted(corpus.accepted["trace_id"].astype(str).tolist())
    true_gold = {tid: (0 if i < 10 else 1) for i, tid in enumerate(ids)}
    noisy_gold = dict(true_gold)
    for tid in ids[:3]:
        noisy_gold[tid] = 1
    for tid in ids[10:13]:
        noisy_gold[tid] = 0
    true_rate = 10 / 100
    reps = 300
    violations = 0
    certified_violations = 0
    for rep in range(reps):
        rng = np.random.default_rng(20_000 + rep)
        order = rng.permutation(len(ids))
        audit_ids = [ids[int(i)] for i in order[:50]]
        audit_labels = pd.DataFrame(
            {
                "trace_id": audit_ids,
                "gold": [noisy_gold[tid] for tid in audit_ids],
                "look": [1] * 25 + [2] * 25,
            }
        )
        recheck_idx = rng.choice(50, size=20, replace=False)
        recheck_labels = pd.DataFrame(
            {
                "trace_id": [audit_ids[int(i)] for i in recheck_idx],
                "gold": [true_gold[audit_ids[int(i)]] for i in recheck_idx],
            }
        )
        result = run_sequential(
            corpus,
            audit_labels,
            looks=2,
            budget=0.999,
            delta=0.1,
            recheck_labels=recheck_labels,
            recheck_share=0.5,
        )
        cert = result.certificate
        if cert["certified"]:
            bound = cert["decision"]["risk_upper_bound"]
            if bound is not None and bound < true_rate - 1e-12:
                certified_violations += 1
        for entry in cert["sequential"]["history"]:
            row = entry["recheck_strata"][0]
            if row["upper_bound_after"] < true_rate - 1e-12:
                violations += 1
                break
    assert violations <= 0.17 * reps
    assert certified_violations <= violations
