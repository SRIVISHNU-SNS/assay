import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from assay import (
    PROOF_SCHEMA,
    ProofError,
    labels_digest,
    read_proof_pack,
    run_oneshot,
    run_twostage,
    verify_proof_pack,
    write_proof_pack,
)
from conftest import labels_for


def _members(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _write_zip(path, members):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)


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
    _write_zip(dst, members)


@pytest.fixture
def proof_setup(standard_corpus):
    labels = labels_for(standard_corpus, {})
    result = run_oneshot(standard_corpus, labels, budget=0.99, delta=0.1)
    return standard_corpus, labels, result


def test_write_read_and_verify_proof_pack(proof_setup, tmp_path):
    corpus, labels, result = proof_setup
    proof = write_proof_pack(
        tmp_path / "proof.assay", result.certificate, corpus, labels, keep=result.keep
    )
    assert proof == str(tmp_path / "proof.assay")
    members = _members(proof)
    assert set(members) == {
        "manifest.json",
        "certificate.json",
        "certificate.md",
        "corpus.parquet",
        "labels.csv",
        "keep.csv",
    }
    manifest = json.loads(members["manifest.json"])
    assert manifest["schema"] == PROOF_SCHEMA
    assert manifest["method"] == "oneshot_cp"
    assert manifest["certified"] is True
    assert manifest["corpus_digest"] == corpus.digest
    assert manifest["labels_digest"] == labels_digest(labels)
    for name, info in manifest["files"].items():
        assert info["bytes"] == len(members[name])
        assert info["sha256"] == hashlib.sha256(members[name]).hexdigest()
    assert members["certificate.md"].startswith(b"# Assay certificate")

    contents = read_proof_pack(proof)
    assert contents.manifest["schema"] == PROOF_SCHEMA
    assert contents.certificate["method"] == "oneshot_cp"
    assert contents.certificate["decision"]["risk_upper_bound"] == pytest.approx(
        result.certificate["decision"]["risk_upper_bound"]
    )
    assert contents.corpus.digest == corpus.digest
    assert contents.labels["trace_id"].tolist() == labels["trace_id"].tolist()
    assert contents.pilot_labels is None and contents.judge_labels is None
    assert contents.keep is not None and int(contents.keep["keep"].sum()) == 13
    assert len(contents.files) == 5

    check = verify_proof_pack(proof)
    assert check.ok, check.problems
    assert any("SHA-256" in note for note in check.notes)
    assert check.certificate["method"] == "oneshot_cp"

    # Passing an existing directory writes proof.assay inside it.
    in_dir = write_proof_pack(tmp_path, result.certificate, corpus, labels, keep=result.keep)
    assert in_dir == str(tmp_path / "proof.assay")
    assert verify_proof_pack(in_dir).ok


def test_proof_pack_tampering_is_rejected(proof_setup, tmp_path):
    corpus, labels, result = proof_setup
    proof = write_proof_pack(
        tmp_path / "proof.assay", result.certificate, corpus, labels, keep=result.keep
    )

    tampered = tmp_path / "tampered.assay"
    original = _members(proof)["labels.csv"]
    changed = original.replace(b",1\r\n", b",0\r\n", 1)
    if changed == original:
        changed = original.replace(b",1\n", b",0\n", 1)
    assert changed != original and len(changed) == len(original)
    _rewrite(proof, tampered, "labels.csv", changed)
    check = verify_proof_pack(tampered)
    assert not check.ok
    assert any("SHA-256" in problem for problem in check.problems)
    with pytest.raises(ProofError, match="SHA-256"):
        read_proof_pack(tampered)

    truncated = tmp_path / "truncated.assay"
    _rewrite(proof, truncated, "labels.csv", b"trace_id,gold\nc0#0,0\n")
    check = verify_proof_pack(truncated)
    assert not check.ok and any("manifest" in problem for problem in check.problems)

    members = _members(proof)
    missing = dict(members)
    missing.pop("labels.csv")
    _write_zip(tmp_path / "missing.assay", missing)
    check = verify_proof_pack(tmp_path / "missing.assay")
    assert not check.ok and any("missing files" in problem for problem in check.problems)

    extra = dict(members)
    extra["notes.txt"] = b"unexpected"
    _write_zip(tmp_path / "extra.assay", extra)
    check = verify_proof_pack(tmp_path / "extra.assay")
    assert not check.ok and any("not listed" in problem for problem in check.problems)

    manifest = json.loads(members["manifest.json"])
    manifest["schema"] = "assay.proof/v0"
    schema_members = dict(members)
    schema_members["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    _write_zip(tmp_path / "schema.assay", schema_members)
    check = verify_proof_pack(tmp_path / "schema.assay")
    assert not check.ok and any("schema" in problem for problem in check.problems)

    bad = tmp_path / "bad.assay"
    bad.write_bytes(b"not a zip file")
    check = verify_proof_pack(bad)
    assert not check.ok and any("not a valid" in problem for problem in check.problems)
    check = verify_proof_pack(tmp_path / "does-not-exist.assay")
    assert not check.ok and any("not found" in problem for problem in check.problems)


def test_proof_pack_recomputes_the_certificate(proof_setup, tmp_path):
    corpus, labels, result = proof_setup
    proof = write_proof_pack(
        tmp_path / "proof.assay", result.certificate, corpus, labels, keep=result.keep
    )

    members = _members(proof)
    forged = json.loads(members["certificate.json"])
    forged["decision"]["risk_upper_bound"] = 0.001
    forged_path = tmp_path / "forged.assay"
    _rewrite(
        proof,
        forged_path,
        "certificate.json",
        (json.dumps(forged, indent=2) + "\n").encode("utf-8"),
        update_manifest=True,
    )
    check = verify_proof_pack(forged_path)
    assert not check.ok
    assert any(
        word in " ".join(check.problems).lower()
        for word in ("certificate", "bound", "decision", "guarantee")
    )

    keep = pd.read_csv(io.BytesIO(members["keep.csv"]))
    keep.loc[0, "keep"] = 1 - int(keep.loc[0, "keep"])
    bad_keep = tmp_path / "bad-keep.assay"
    _rewrite(
        proof,
        bad_keep,
        "keep.csv",
        keep.to_csv(index=False).encode("utf-8"),
        update_manifest=True,
    )
    check = verify_proof_pack(bad_keep)
    assert not check.ok and any("keep" in problem.lower() for problem in check.problems)

    no_keep = write_proof_pack(tmp_path / "no-keep.assay", result.certificate, corpus, labels)
    check = verify_proof_pack(no_keep)
    assert not check.ok and any("keep.csv" in problem for problem in check.problems)


def test_uncertified_proof_pack_verifies_without_keep(standard_corpus, tmp_path):
    labels = labels_for(standard_corpus, {})
    labels["gold"] = 0
    result = run_oneshot(standard_corpus, labels, budget=0.0001, delta=0.1)
    assert result.certificate["certified"] is False
    proof = write_proof_pack(
        tmp_path / "uncertified.assay", result.certificate, standard_corpus, labels
    )
    contents = read_proof_pack(proof)
    assert contents.keep is None
    check = verify_proof_pack(proof)
    assert check.ok, check.problems


def test_judge_screened_proof_pack_roundtrip(proof_setup, tmp_path):
    corpus, labels, _ = proof_setup
    judge = pd.DataFrame(
        {"trace_id": corpus.accepted["trace_id"].astype(str), "judge_label": "1"}
    )
    result = run_oneshot(corpus, labels, budget=0.99, delta=0.1, judge_labels=judge)
    proof = write_proof_pack(
        tmp_path / "judge.assay",
        result.certificate,
        corpus,
        labels,
        judge_labels=judge,
        keep=result.keep,
    )
    contents = read_proof_pack(proof)
    assert contents.judge_labels is not None
    assert list(contents.judge_labels.columns) == ["trace_id", "judge_label"]
    check = verify_proof_pack(proof)
    assert check.ok, check.problems

    # An unscreened certificate with judge labels is inconsistent.
    unscreened = run_oneshot(corpus, labels, budget=0.99, delta=0.1)
    extra_judge = write_proof_pack(
        tmp_path / "extra-judge.assay",
        unscreened.certificate,
        corpus,
        labels,
        judge_labels=judge,
        keep=unscreened.keep,
    )
    check = verify_proof_pack(extra_judge)
    assert not check.ok and any("judge labels" in problem for problem in check.problems)

    # A screened certificate without the judge labels cannot be verified.
    missing_judge = write_proof_pack(
        tmp_path / "missing-judge.assay", result.certificate, corpus, labels, keep=result.keep
    )
    check = verify_proof_pack(missing_judge)
    assert not check.ok and any("missing judge_labels.csv" in problem for problem in check.problems)

    # Changing the judge labels changes the screening digest even if the manifest is updated.
    changed = judge.copy()
    changed.loc[0, "judge_label"] = "0"
    tampered = tmp_path / "changed-judge.assay"
    _rewrite(
        proof,
        tampered,
        "judge_labels.csv",
        changed.to_csv(index=False).encode("utf-8"),
        update_manifest=True,
    )
    check = verify_proof_pack(tampered)
    assert not check.ok
    assert any("screening" in problem.lower() or "judge" in problem.lower() for problem in check.problems)


def test_twostage_proof_pack_roundtrip(big_corpus, tmp_path):
    labels = labels_for(big_corpus, {})
    split = len(labels) // 2
    pilot = labels.iloc[:split].reset_index(drop=True)
    cert_labels = labels.iloc[split:].reset_index(drop=True)
    result = run_twostage(big_corpus, pilot, cert_labels, budget=0.99, delta=0.1)
    assert result.certificate["certified"] is True
    proof = write_proof_pack(
        tmp_path / "twostage.assay",
        result.certificate,
        big_corpus,
        cert_labels,
        pilot_labels=pilot,
        keep=result.keep,
    )
    contents = read_proof_pack(proof)
    assert contents.pilot_labels is not None
    assert contents.pilot_labels["trace_id"].tolist() == pilot["trace_id"].tolist()
    check = verify_proof_pack(proof)
    assert check.ok, check.problems

    missing_pilot = write_proof_pack(
        tmp_path / "missing-pilot.assay", result.certificate, big_corpus, cert_labels, keep=result.keep
    )
    check = verify_proof_pack(missing_pilot)
    assert not check.ok and any("missing pilot_labels.csv" in problem for problem in check.problems)

    oneshot = run_oneshot(big_corpus, cert_labels, budget=0.99, delta=0.1)
    extra_pilot = write_proof_pack(
        tmp_path / "extra-pilot.assay",
        oneshot.certificate,
        big_corpus,
        cert_labels,
        pilot_labels=pilot,
        keep=oneshot.keep,
    )
    check = verify_proof_pack(extra_pilot)
    assert not check.ok and any(
        "pilot labels for a method that does not use them" in problem for problem in check.problems
    )
