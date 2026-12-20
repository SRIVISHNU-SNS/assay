"""Assay Studio: a zero-setup local browser workbench.

``assay studio`` starts a small standard-library HTTP server on 127.0.0.1 and
opens one branded page. A lab can drop in a corpus, see it, draw a blinded
design with a ready-to-use rater app, ingest returned sheets, certify a
retained set, download a one-file proof pack, and verify it. Files stay on the
machine; there is no account, database, build step, or network call.

The server is deliberately small and dependency-free. It is a convenience
layer over the same library calls the CLI and Python API use, so Studio output
is ordinary Assay output and can always be reproduced from the command line.
"""

from __future__ import annotations

import json
import mimetypes
import secrets
import threading
import webbrowser
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

from assay.audit import (
    AuditError,
    design_audit,
    ingest_labels,
    ingest_report_markdown,
    labels_digest,
    load_labels,
    write_design,
    write_labels,
)
from assay.certificate import (
    certificate_markdown,
    run_oneshot,
    run_sequential,
    run_twostage,
    write_certificate,
)
from assay.corpus import (
    Corpus,
    CorpusError,
    build_corpus,
    detect_columns,
    load_traces,
    read_table,
    stratum_label,
)
from assay.proof import PROOF_FILENAME, verify_proof_pack, write_proof_pack
from assay.report import build_report

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
STUDIO_HTML = Path(__file__).with_name("studio.html")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")


def _safe_name(name: str, fallback: str) -> str:
    candidate = Path(str(name or "")).name.strip()
    if not candidate or candidate in (".", ".."):
        candidate = fallback
    return candidate


def _optional_table(path: Path | None):
    return read_table(path) if path is not None and path.exists() else None


def _corpus_summary(corpus: Corpus) -> dict:
    return {
        "n_prompts": corpus.n_prompts,
        "n_traces": corpus.n_traces,
        "n_accepted": corpus.n_accepted,
        "has_group": corpus.has_group,
        "digest": corpus.digest,
        "strata": [
            {
                "name": stratum_label(key),
                "weight": int(corpus.strata.iloc[i]["n_traces"]),
                "prompts": int(corpus.strata.iloc[i]["n_prompts"]),
            }
            for i, key in enumerate(corpus.keys)
        ],
    }


def _labels_summary(labels) -> dict:
    return {
        "n_labels": int(len(labels)),
        "n_wrong": int((labels["gold"] == 0).sum()) if len(labels) else 0,
        "has_look": "look" in labels.columns,
        "looks": (
            int(labels["look"].max()) if "look" in labels.columns and len(labels) else None
        ),
    }


@dataclass
class StudioState:
    corpus_path: Path | None = None
    corpus: Corpus | None = None
    columns: dict = field(default_factory=dict)
    raw_columns: list = field(default_factory=list)
    labels_path: Path | None = None
    labels: object | None = None
    pilot_path: Path | None = None
    pilot_labels: object | None = None
    judge_path: Path | None = None
    judge_labels: object | None = None
    seed_path: Path | None = None
    seed_items: object | None = None
    rater_a_path: Path | None = None
    rater_b_path: Path | None = None
    adjudication_path: Path | None = None
    proof_upload_path: Path | None = None
    design: object | None = None
    design_dir: Path | None = None
    ingest_report: str | None = None
    result_summary: dict | None = None
    proof_path: Path | None = None


class StudioServer(ThreadingHTTPServer):
    """HTTP server carrying the Studio state and download tokens."""

    daemon_threads = True

    def __init__(self, address, workdir: str | Path):
        super().__init__(address, StudioHandler)
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.state = StudioState()
        self.lock = threading.Lock()
        self._downloads: dict[str, Path] = {}
        self._tokens: dict[str, str] = {}

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"

    def link(self, path: str | Path) -> str:
        target = Path(path).resolve()
        key = str(target)
        token = self._tokens.get(key)
        if token is None:
            token = secrets.token_hex(16)
            self._tokens[key] = token
            self._downloads[token] = target
        return f"/download/{token}"

    def lookup(self, token: str) -> Path | None:
        return self._downloads.get(token)

    def links(self, paths: dict[str, str | Path]) -> dict[str, str]:
        out = {}
        for name, path in paths.items():
            if path is not None and Path(path).exists():
                out[name] = self.link(path)
        return out

    def clear_result(self) -> None:
        self.state.result_summary = None
        self.state.proof_path = None

    def clear_analysis(self) -> None:
        self.state.design = None
        self.state.design_dir = None
        self.state.labels = None
        self.state.labels_path = None
        self.state.pilot_labels = None
        self.state.pilot_path = None
        self.state.ingest_report = None
        self.clear_result()

    def summary(self) -> dict:
        state = self.state
        design_summary = None
        if state.design is not None and state.design_dir is not None:
            meta = state.design.meta
            design_summary = {
                "n_sampled": meta.get("n_sampled"),
                "n_seeds": meta.get("n_seeds", 0),
                "stage": meta.get("stage"),
                "allocation": meta.get("allocation"),
                "seed": meta.get("seed"),
                "looks": meta.get("looks"),
                "strata": meta.get("strata", []),
                "links": self.links(
                    {
                        "rater_packet": state.design_dir / "rater_packet.zip",
                        "rater": state.design_dir / "rater.html",
                        "sheet": state.design_dir / "sheet.csv",
                        "key": state.design_dir / "key.csv",
                        "instructions": state.design_dir / "RATER_INSTRUCTIONS.md",
                        "design_json": state.design_dir / "design.json",
                    }
                ),
            }
        labels_summary = _labels_summary(state.labels) if state.labels is not None else None
        if labels_summary is not None and state.labels_path is not None:
            labels_summary["links"] = self.links({"labels": state.labels_path})
        return {
            "workdir": str(self.workdir),
            "corpus": _corpus_summary(state.corpus) if state.corpus is not None else None,
            "columns": state.columns,
            "raw_columns": state.raw_columns,
            "labels": labels_summary,
            "pilot_labels": state.pilot_labels is not None,
            "judge_labels": state.judge_labels is not None,
            "seed_items": state.seed_items is not None,
            "design": design_summary,
            "ingest_report": state.ingest_report,
            "result": state.result_summary,
            "proof_upload": state.proof_upload_path is not None,
        }


def _json_bytes(payload) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, fmt, *args):  # noqa: A003 - match BaseHTTPRequestHandler
        # Keep the console quiet; the page shows errors.
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, status: int = 200) -> None:
        self._send(status, _json_bytes(payload), "application/json; charset=utf-8")

    def _error(self, exc, status: int = 400) -> None:
        self._json({"error": str(exc)}, status=status)

    def _body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("upload is too large")
        return self.rfile.read(length) if length else b""

    def _json_body(self) -> dict:
        raw = self._body()
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                if not STUDIO_HTML.exists():
                    self._send(500, b"studio.html is missing from the package", "text/plain")
                    return
                self._send(200, STUDIO_HTML.read_bytes(), "text/html; charset=utf-8")
                return
            if path == "/api/state":
                self._json(self.server.summary())
                return
            if path == "/api/report":
                query = parse_qs(parsed.query)
                self._json(self._report(query))
                return
            if path.startswith("/download/"):
                token = path[len("/download/") :]
                target = self.server.lookup(token)
                if target is None or not target.exists():
                    self._error("download not found", HTTPStatus.NOT_FOUND)
                    return
                body = target.read_bytes()
                content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if target.suffix == ".assay":
                    content_type = "application/octet-stream"
                filename = target.name
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Content-Disposition",
                    f"attachment; filename=\"{filename}\"; filename*=UTF-8''{quote(filename)}",
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            self._error("not found", HTTPStatus.NOT_FOUND)
        except (CorpusError, AuditError, ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            self._error(exc)
        except Exception as exc:  # pragma: no cover - defensive, keep the server alive
            self._error(f"unexpected error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            with self.server.lock:
                if path == "/api/upload":
                    query = parse_qs(parsed.query)
                    kind = (query.get("kind") or [""])[0]
                    name = (query.get("name") or [""])[0]
                    self._json(self._upload(kind, name))
                    return
                if path == "/api/design":
                    self._json(self._design(self._json_body()))
                    return
                if path == "/api/ingest":
                    self._json(self._ingest(self._json_body()))
                    return
                if path == "/api/certify":
                    self._json(self._certify(self._json_body()))
                    return
                if path == "/api/verify":
                    self._json(self._verify(self._json_body()))
                    return
                if path == "/api/reset":
                    self.server.state = StudioState()
                    self._json({"ok": True, "state": self.server.summary()})
                    return
                self._error("not found", HTTPStatus.NOT_FOUND)
        except (CorpusError, AuditError, ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            self._error(exc)
        except Exception as exc:  # pragma: no cover - defensive, keep the server alive
            self._error(f"unexpected error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    # ------------------------------------------------------------- uploads
    def _upload(self, kind: str, name: str) -> dict:
        if kind not in {
            "corpus",
            "labels",
            "pilot_labels",
            "judge_labels",
            "seed_items",
            "rater_a",
            "rater_b",
            "adjudication",
            "proof",
        }:
            raise ValueError(f"unknown upload kind {kind!r}")
        data = self._body()
        if not data:
            raise ValueError("the uploaded file is empty")
        folder = self.server.workdir / ("corpus" if kind == "corpus" else "uploads")
        folder.mkdir(parents=True, exist_ok=True)
        filename = _safe_name(name, f"{kind}.csv")
        target = folder / f"{_stamp()}-{filename}"
        target.write_bytes(data)
        state = self.server.state

        if kind == "corpus":
            raw = read_table(target)
            try:
                traces = load_traces(target, auto_columns=True)
                corpus = build_corpus(traces)
            except CorpusError:
                # Keep the file so the page can show the detected columns and
                # the user can rename columns and upload again.
                state.corpus_path = target
                state.corpus = None
                state.columns = detect_columns(raw.columns)
                state.raw_columns = [str(c) for c in raw.columns]
                raise
            state.corpus_path = target
            state.corpus = corpus
            state.columns = detect_columns(raw.columns)
            state.raw_columns = [str(c) for c in raw.columns]
            self.server.clear_analysis()
            state.judge_labels = None
            state.judge_path = None
            return {
                "kind": kind,
                "name": filename,
                "corpus": _corpus_summary(corpus),
                "columns": state.columns,
                "raw_columns": state.raw_columns,
                "state": self.server.summary(),
            }

        if kind in ("labels", "pilot_labels"):
            labels = load_labels(target)
            if kind == "labels":
                state.labels_path = target
                state.labels = labels
            else:
                state.pilot_path = target
                state.pilot_labels = labels
            self.server.clear_result()
            return {
                "kind": kind,
                "name": filename,
                "labels": _labels_summary(labels),
                "state": self.server.summary(),
            }

        if kind == "judge_labels":
            table = read_table(target)
            state.judge_path = target
            state.judge_labels = table
            self.server.clear_result()
            return {
                "kind": kind,
                "name": filename,
                "rows": int(len(table)),
                "state": self.server.summary(),
            }

        if kind == "seed_items":
            table = read_table(target)
            state.seed_path = target
            state.seed_items = table
            return {
                "kind": kind,
                "name": filename,
                "rows": int(len(table)),
                "state": self.server.summary(),
            }

        if kind == "proof":
            state.proof_upload_path = target
            return {"kind": kind, "name": filename, "state": self.server.summary()}

        table = read_table(target)
        if kind == "rater_a":
            state.rater_a_path = target
        elif kind == "rater_b":
            state.rater_b_path = target
        else:
            state.adjudication_path = target
        return {
            "kind": kind,
            "name": filename,
            "rows": int(len(table)),
            "state": self.server.summary(),
        }

    # ------------------------------------------------------------- actions
    def _report(self, query: dict) -> dict:
        state = self.server.state
        if state.corpus is None:
            raise CorpusError("load a corpus first")
        budget = float((query.get("budget") or ["0.05"])[0])
        delta = float((query.get("delta") or ["0.1"])[0])
        rule = (query.get("rule") or ["threshold"])[0]
        simultaneous = (query.get("simultaneous") or ["bonferroni"])[0]
        markdown = build_report(
            state.corpus,
            state.labels,
            budget=budget,
            delta=delta,
            rule=rule,
            simultaneous=simultaneous,
            judge_labels=state.judge_labels,
        )
        return {"markdown": markdown}

    def _design(self, body: dict) -> dict:
        state = self.server.state
        if state.corpus is None:
            raise CorpusError("load a corpus first")
        n = int(body.get("n", 200))
        if n <= 0:
            raise AuditError("n must be positive")
        allocation = str(body.get("allocation", "proportional"))
        seed = int(body.get("seed", 2026))
        response_tail = int(body.get("response_tail", 3000))
        looks = body.get("looks")
        if looks in (None, ""):
            looks = None
        else:
            looks = int(looks)
        budget = float(body.get("budget", 0.05))
        rule = str(body.get("rule", "threshold"))
        for_cert = bool(body.get("for_cert", False))

        target_keys = None
        exclude = None
        extra = None
        stage = "audit"
        if for_cert:
            if state.pilot_labels is None:
                raise AuditError("drawing a certification sample needs uploaded pilot labels")
            pilot = state.pilot_labels
            pilot_result = run_oneshot(
                state.corpus,
                pilot,
                budget=budget,
                delta=0.1,
                rule=rule,
                method="plugin",
                judge_labels=state.judge_labels,
            )
            mask = pilot_result.choice["mask"]
            target_keys = [pilot_result.counts.keys[i] for i in np.flatnonzero(mask)]
            if not target_keys:
                raise AuditError("the pilot rule retained nothing at this budget")
            exclude = set(pilot["trace_id"].astype(str))
            stage = "certification"
            extra = {
                "stage": "certification",
                "pilot_labels_digest": labels_digest(pilot),
                "pilot_rule": pilot_result.choice["rule"],
                "pilot_retained": [stratum_label(k) for k in target_keys],
                "pilot_budget": budget,
            }

        design = design_audit(
            state.corpus,
            n,
            allocation=allocation,
            seed=seed,
            response_tail_chars=response_tail,
            target_keys=target_keys,
            exclude_trace_ids=exclude,
            stage=stage,
            extra_meta=extra,
            seed_items=state.seed_items,
            judge_labels=state.judge_labels,
            looks=looks,
        )
        design_dir = self.server.workdir / "design" / _stamp()
        write_design(design, design_dir)
        packet = design_dir / "rater_packet.zip"
        with zipfile.ZipFile(packet, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("sheet.csv", "rater.html", "RATER_INSTRUCTIONS.md"):
                archive.write(design_dir / name, name)
            responses = design_dir / "responses"
            if responses.exists():
                for response in sorted(responses.glob("*.txt")):
                    archive.write(response, f"responses/{response.name}")
        state.design = design
        state.design_dir = design_dir
        state.ingest_report = None
        self.server.clear_result()
        return {"state": self.server.summary()}

    def _ingest(self, body: dict) -> dict:
        state = self.server.state
        if state.design is None or state.design_dir is None:
            raise AuditError("draw an audit design first")
        if state.rater_a_path is None:
            raise AuditError("upload rater A's sheet first")
        key_path = state.design_dir / "key.csv"
        key = read_table(key_path)
        rater_a = read_table(state.rater_a_path)
        rater_b = _optional_table(state.rater_b_path)
        adjudication = _optional_table(state.adjudication_path)
        result = ingest_labels(
            key,
            rater_a,
            rater_b,
            adjudication,
            uncertain_as=str(body.get("uncertain_as", "wrong")),
            allow_unresolved=bool(body.get("allow_unresolved", False)),
        )
        labels_dir = self.server.workdir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        labels_path = labels_dir / f"labels-{_stamp()}.csv"
        write_labels(result.labels, labels_path)
        state.labels = result.labels
        state.labels_path = labels_path
        state.ingest_report = ingest_report_markdown(result.report)
        self.server.clear_result()
        return {"state": self.server.summary()}

    def _certify(self, body: dict) -> dict:
        state = self.server.state
        if state.corpus is None:
            raise CorpusError("load a corpus first")
        if state.labels is None:
            raise AuditError("ingest rater labels first, or upload a labels file")
        method = str(body.get("method", "certified"))
        budget = float(body.get("budget", 0.05))
        delta = float(body.get("delta", 0.1))
        rule = str(body.get("rule", "threshold"))
        simultaneous = str(body.get("simultaneous", "bonferroni"))
        judge = state.judge_labels
        if method == "twostage":
            if state.pilot_labels is None:
                raise AuditError("twostage certification needs uploaded pilot labels")
            result = run_twostage(
                state.corpus,
                state.pilot_labels,
                state.labels,
                budget=budget,
                delta=delta,
                rule=rule,
                judge_labels=judge,
            )
        elif method == "sequential":
            looks = body.get("looks")
            if looks in (None, ""):
                if state.design is not None and state.design.meta.get("looks"):
                    looks = state.design.meta["looks"]
                elif "look" in state.labels.columns:
                    looks = int(state.labels["look"].max())
                else:
                    raise AuditError("sequential certification needs a labels file with a look column")
            result = run_sequential(
                state.corpus,
                state.labels,
                looks=int(looks),
                budget=budget,
                delta=delta,
                rule=rule,
                simultaneous=simultaneous,
                judge_labels=judge,
            )
        elif method == "plugin":
            result = run_oneshot(
                state.corpus,
                state.labels,
                budget=budget,
                delta=delta,
                rule=rule,
                method="plugin",
                judge_labels=judge,
            )
        elif method == "certified":
            result = run_oneshot(
                state.corpus,
                state.labels,
                budget=budget,
                delta=delta,
                rule=rule,
                simultaneous=simultaneous,
                method="certified",
                judge_labels=judge,
            )
        else:
            raise ValueError("method must be certified, twostage, sequential, or plugin")

        cert_dir = self.server.workdir / "results" / _stamp()
        paths = write_certificate(result.certificate, cert_dir, result.keep)
        proof = write_proof_pack(
            cert_dir / PROOF_FILENAME,
            result.certificate,
            state.corpus,
            state.labels,
            pilot_labels=state.pilot_labels if method == "twostage" else None,
            judge_labels=judge,
            keep=result.keep,
        )
        state.proof_path = Path(proof)
        cert = result.certificate
        decision = cert.get("decision") or {}
        summary = {
            "method": cert.get("method"),
            "certified": cert.get("certified"),
            "n_retained": decision.get("n_retained"),
            "fraction_retained": decision.get("fraction_retained"),
            "risk_upper_bound": decision.get("risk_upper_bound"),
            "budget": budget,
            "markdown": certificate_markdown(cert),
            "links": self.server.links(
                {
                    "certificate": paths.get("certificate"),
                    "summary": paths.get("summary"),
                    "keep": paths.get("keep"),
                    "proof": proof,
                }
            ),
        }
        state.result_summary = summary
        return {"state": self.server.summary(), "result": summary}

    def _verify(self, body: dict) -> dict:
        state = self.server.state
        use = str(body.get("use", "current"))
        if use == "upload":
            if state.proof_upload_path is None:
                raise AuditError("upload a proof.assay file first")
            path = state.proof_upload_path
        else:
            if state.proof_path is None:
                raise AuditError("certify a result first, or verify an uploaded proof pack")
            path = state.proof_path
        result = verify_proof_pack(path)
        certificate = result.certificate or {}
        decision = certificate.get("decision") or {}
        return {
            "ok": result.ok,
            "problems": result.problems,
            "notes": result.notes,
            "method": certificate.get("method"),
            "certified": certificate.get("certified"),
            "n_retained": decision.get("n_retained"),
            "risk_upper_bound": decision.get("risk_upper_bound"),
            "path": str(path),
        }


def create_server(
    workdir: str | Path = "assay-studio",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> StudioServer:
    """Create a Studio server. Pass port 0 to let the OS choose one."""
    return StudioServer((host, int(port)), workdir)


def serve(
    workdir: str | Path = "assay-studio",
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Run Studio until interrupted."""
    server = create_server(workdir=workdir, host=host, port=port)
    print(f"Assay Studio: {server.url}")
    print(f"Files stay in {server.workdir.resolve()}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(server.url)
        except Exception:  # pragma: no cover - headless environments
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("")
    finally:
        server.server_close()
