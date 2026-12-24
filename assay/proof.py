"""Portable proof packs: one file that carries everything needed to verify.

A proof pack is a zip archive with a ``.assay`` suffix. It embeds a minimal
canonical corpus, the resolved audit labels, the optional pilot, judge, and
recheck labels, the keep list, the certificate and its markdown summary, and
a manifest that records the SHA-256 of every member. ``assay verify
proof.assay`` checks the manifest and then recomputes the certificate
offline, with no separate corpus, labels, or judge file to find.

The pack does not make the underlying assumptions stronger: it shows that
the certificate is internally consistent with the data inside the pack. It
cannot prove that the labels are correct or that the sample followed the
design. It does make a result easy to hand to a reviewer and hard to edit by
accident, because a changed byte fails the manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from assay._version import __version__
from assay.audit import validate_labels_frame
from assay.certificate import certificate_markdown, verify_certificate
from assay.corpus import Corpus, build_corpus
from assay.judge import JudgeScreen, screen_corpus

PROOF_SCHEMA = "assay.proof/v1"
PROOF_SUFFIX = ".assay"
PROOF_FILENAME = "proof.assay"


class ProofError(ValueError):
    """Raised when a proof pack is malformed or fails its manifest."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_corpus_bytes(corpus: Corpus) -> bytes:
    columns = ["trace_id", "prompt_id", "verdict"]
    if corpus.has_group:
        columns.append("group")
    frame = corpus.traces[columns].copy()
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _labels_bytes(labels: pd.DataFrame) -> bytes:
    return labels.to_csv(index=False).encode("utf-8")


def _judge_bytes(corpus: Corpus, judge_labels) -> bytes:
    screen = screen_corpus(corpus, judge_labels)
    table = screen.labels[["trace_id", "judge_label"]].copy()
    return table.to_csv(index=False).encode("utf-8")


def _write_member(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def write_proof_pack(
    path: str | Path,
    certificate: dict,
    corpus: Corpus,
    labels: pd.DataFrame,
    *,
    pilot_labels: pd.DataFrame | None = None,
    judge_labels: pd.DataFrame | JudgeScreen | None = None,
    keep: pd.DataFrame | None = None,
    recheck_labels: pd.DataFrame | None = None,
) -> str:
    """Write a self-contained ``.assay`` proof pack and return its path."""
    target = Path(path)
    if target.exists() and target.is_dir():
        target = target / PROOF_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, bytes] = {
        "certificate.json": (json.dumps(certificate, indent=2) + "\n").encode("utf-8"),
        "certificate.md": certificate_markdown(certificate).encode("utf-8"),
        "corpus.parquet": _canonical_corpus_bytes(corpus),
        "labels.csv": _labels_bytes(labels),
    }
    if pilot_labels is not None:
        payloads["pilot_labels.csv"] = _labels_bytes(pilot_labels)
    if judge_labels is not None:
        payloads["judge_labels.csv"] = _judge_bytes(corpus, judge_labels)
    if recheck_labels is not None:
        payloads["recheck_labels.csv"] = _labels_bytes(recheck_labels)
    if keep is not None:
        keep_frame = keep.copy()
        keep_frame["trace_id"] = keep_frame["trace_id"].astype(str)
        payloads["keep.csv"] = keep_frame.to_csv(index=False).encode("utf-8")

    files = {
        name: {"sha256": _sha256(data), "bytes": len(data)}
        for name, data in sorted(payloads.items())
    }
    manifest = {
        "schema": PROOF_SCHEMA,
        "assay_version": __version__,
        "created_at": _now(),
        "certificate_schema": certificate.get("schema"),
        "method": certificate.get("method"),
        "certified": certificate.get("certified"),
        "corpus_digest": (certificate.get("corpus") or {}).get("digest"),
        "labels_digest": (certificate.get("audit") or {}).get("labels_digest"),
        "files": files,
    }
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        _write_member(archive, "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        for name, data in payloads.items():
            _write_member(archive, name, data)
    return str(target)


@dataclass
class ProofContents:
    """The verified contents of a proof pack."""

    path: str
    manifest: dict
    certificate: dict
    corpus: Corpus
    labels: pd.DataFrame
    pilot_labels: pd.DataFrame | None
    judge_labels: pd.DataFrame | None
    keep: pd.DataFrame | None
    files: dict[str, bytes]
    recheck_labels: pd.DataFrame | None = None


def _read_table_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


def read_proof_pack(path: str | Path) -> ProofContents:
    """Open a proof pack, check the manifest hashes, and parse its contents."""
    target = Path(path)
    if not target.exists():
        raise ProofError(f"proof pack not found: {target}")
    try:
        archive = zipfile.ZipFile(target, "r")
    except zipfile.BadZipFile as exc:
        raise ProofError(f"not a valid .assay proof pack: {target}") from exc
    with archive:
        names = set(archive.namelist())
        if "manifest.json" not in names:
            raise ProofError("proof pack has no manifest.json")
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProofError("proof pack manifest is not valid JSON") from exc
        if manifest.get("schema") != PROOF_SCHEMA:
            raise ProofError(
                f"proof pack schema is {manifest.get('schema')!r}; expected {PROOF_SCHEMA!r}"
            )
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ProofError("proof pack manifest has no files table")
        listed = set(files)
        missing = sorted(listed - names)
        if missing:
            raise ProofError(f"proof pack is missing files listed in the manifest: {missing}")
        extra = sorted(names - listed - {"manifest.json"})
        if extra:
            raise ProofError(f"proof pack has files not listed in the manifest: {extra}")
        contents: dict[str, bytes] = {}
        for name in sorted(listed):
            data = archive.read(name)
            info = files[name]
            expected_bytes = info.get("bytes")
            if expected_bytes is not None and int(expected_bytes) != len(data):
                raise ProofError(f"{name}: size does not match the manifest")
            if info.get("sha256") != _sha256(data):
                raise ProofError(f"{name}: SHA-256 does not match the manifest")
            contents[name] = data

    for required in ("certificate.json", "corpus.parquet", "labels.csv"):
        if required not in contents:
            raise ProofError(f"proof pack is missing {required}")
    try:
        certificate = json.loads(contents["certificate.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProofError("certificate.json is not valid JSON") from exc
    if not isinstance(certificate, dict):
        raise ProofError("certificate.json is not a JSON object")
    try:
        corpus = build_corpus(pd.read_parquet(io.BytesIO(contents["corpus.parquet"])))
    except Exception as exc:
        raise ProofError(f"could not read the embedded corpus: {exc}") from exc
    try:
        labels = validate_labels_frame(_read_table_bytes(contents["labels.csv"]), "proof labels.csv")
    except Exception as exc:
        raise ProofError(f"could not read the embedded labels: {exc}") from exc
    pilot = None
    if "pilot_labels.csv" in contents:
        try:
            pilot = validate_labels_frame(
                _read_table_bytes(contents["pilot_labels.csv"]), "proof pilot_labels.csv"
            )
        except Exception as exc:
            raise ProofError(f"could not read the embedded pilot labels: {exc}") from exc
    judge = None
    if "judge_labels.csv" in contents:
        judge = _read_table_bytes(contents["judge_labels.csv"])
    recheck = None
    if "recheck_labels.csv" in contents:
        try:
            recheck = validate_labels_frame(
                _read_table_bytes(contents["recheck_labels.csv"]), "proof recheck_labels.csv"
            )
        except Exception as exc:
            raise ProofError(f"could not read the embedded recheck labels: {exc}") from exc
    keep = None
    if "keep.csv" in contents:
        keep = _read_table_bytes(contents["keep.csv"])
    return ProofContents(
        path=str(target),
        manifest=manifest,
        certificate=certificate,
        corpus=corpus,
        labels=labels,
        pilot_labels=pilot,
        judge_labels=judge,
        keep=keep,
        files=contents,
        recheck_labels=recheck,
    )


@dataclass
class ProofVerification:
    ok: bool
    problems: list[str]
    notes: list[str]
    certificate: dict | None = None
    manifest: dict | None = None


def verify_proof_pack(path: str | Path) -> ProofVerification:
    """Check a proof pack's manifest and recompute its certificate offline."""
    try:
        contents = read_proof_pack(path)
    except ProofError as exc:
        return ProofVerification(False, [str(exc)], [])
    except (OSError, ValueError) as exc:
        return ProofVerification(False, [f"could not read the proof pack: {exc}"], [])

    cert = contents.certificate
    method = cert.get("method")
    problems: list[str] = []
    notes: list[str] = []
    if method == "twostage_cp" and contents.pilot_labels is None:
        problems.append("pilot_labels: this proof pack is missing pilot_labels.csv")
    if method != "twostage_cp" and contents.pilot_labels is not None:
        problems.append("pilot_labels: this proof pack has pilot labels for a method that does not use them")
    has_screening = "screening" in cert
    if has_screening and contents.judge_labels is None:
        problems.append("judge_labels: this proof pack is missing judge_labels.csv")
    if not has_screening and contents.judge_labels is not None:
        problems.append("judge_labels: this proof pack has judge labels for an unscreened certificate")
    has_recheck = "recheck" in cert
    if has_recheck and contents.recheck_labels is None:
        problems.append("recheck_labels: this proof pack is missing recheck_labels.csv")
    if not has_recheck and contents.recheck_labels is not None:
        problems.append(
            "recheck_labels: this proof pack has recheck labels for a certificate without a recheck block"
        )
    decision = cert.get("decision") if isinstance(cert.get("decision"), dict) else {}
    if decision.get("keep_digest") is not None and contents.keep is None:
        problems.append("keep: this proof pack is missing keep.csv")
    if problems:
        return ProofVerification(False, problems, notes, certificate=cert, manifest=contents.manifest)

    check = verify_certificate(
        cert,
        contents.corpus,
        contents.labels,
        pilot_labels=contents.pilot_labels,
        keep=contents.keep,
        judge_labels=contents.judge_labels if has_screening else None,
        recheck_labels=contents.recheck_labels if has_recheck else None,
    )
    problems.extend(check.problems)
    notes.extend(check.notes)
    notes.append(
        f"Proof pack checked: {len(contents.files)} embedded files, all SHA-256 hashes match the manifest."
    )
    return ProofVerification(
        ok=not problems,
        problems=problems,
        notes=notes,
        certificate=cert,
        manifest=contents.manifest,
    )
