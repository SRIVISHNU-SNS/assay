import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import pandas as pd
import pytest

from assay.studio import create_server
from conftest import standard_prompts, traces_from_prompts


def _url(base, path):
    if not path.startswith("/"):
        return base + path
    return urllib.parse.urljoin(base, path)


def _request(url, *, payload=None, data=None, headers=None, method=None):
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers = {**(headers or {}), "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def _json(base, path, payload=None):
    url = _url(base, path)
    method = "POST" if payload is not None else "GET"
    code, body, _ = _request(url, payload=payload, method=method)
    return code, json.loads(body)


def _raw(base, path):
    code, body, headers = _request(_url(base, path), method="GET")
    return code, body, headers


def _upload(base, kind, name, data: bytes):
    url = base + (
        "api/upload?kind="
        + urllib.parse.quote(kind)
        + "&name="
        + urllib.parse.quote(name)
    )
    code, body, _ = _request(
        url,
        data=data,
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    return code, json.loads(body)


def _aliased_corpus_bytes():
    traces = traces_from_prompts(standard_prompts()).rename(
        columns={
            "trace_id": "ID",
            "prompt_id": "question_id",
            "verdict": "Correct",
            "problem": "Question",
            "reference": "Answer",
            "response": "Generation",
        }
    )
    return traces.to_csv(index=False).encode("utf-8")


@pytest.fixture
def studio(tmp_path):
    server = create_server(workdir=tmp_path / "studio", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_studio_full_flow(studio):
    server, tmp_path = studio
    base = server.url

    code, page, headers = _raw(base, "/")
    assert code == 200
    assert b"assay" in page and b"studio" in page and b"localStorage" not in page
    assert headers["Content-Type"].startswith("text/html")

    code, state = _json(base, "api/state")
    assert code == 200 and state["corpus"] is None and state["result"] is None

    # Upload an aliased corpus; columns are detected automatically.
    code, data = _upload(base, "corpus", "corpus.csv", _aliased_corpus_bytes())
    assert code == 200, data
    assert data["corpus"]["n_prompts"] == 9 and data["corpus"]["n_accepted"] == 13
    assert data["columns"]["trace_id"] == "ID"
    assert data["columns"]["prompt_id"] == "question_id"
    assert data["columns"]["verdict"] == "Correct"
    assert data["columns"]["problem"] == "Question"

    code, report = _json(base, "api/report?budget=0.99&delta=0.1")
    assert code == 200 and "# Assay report" in report["markdown"]

    # Upload a judge screen (all clean) so the design and proof carry it.
    corpus = server.state.corpus
    judge = pd.DataFrame(
        {"trace_id": corpus.accepted["trace_id"].astype(str), "judge_label": "1"}
    )
    code, data = _upload(base, "judge_labels", "judge.csv", judge.to_csv(index=False).encode())
    assert code == 200 and data["state"]["judge_labels"] is True

    # Draw a sequential design.
    code, data = _json(
        base,
        "api/design",
        {"n": 8, "allocation": "equal", "seed": 2, "looks": 2},
    )
    assert code == 200, data
    design = data["state"]["design"]
    assert design["n_sampled"] == 8 and design["looks"] == 2
    assert design["stage"] == "audit"
    links = design["links"]
    assert set(links) >= {
        "rater_packet",
        "rater",
        "sheet",
        "key",
        "instructions",
        "design_json",
    }

    code, packet, _ = _raw(base, links["rater_packet"])
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(packet)) as archive:
        names = set(archive.namelist())
    assert {"sheet.csv", "rater.html", "RATER_INSTRUCTIONS.md"} <= names
    assert "key.csv" not in names
    code, rater_page, _ = _raw(base, links["rater"])
    assert code == 200 and b"localStorage" in rater_page

    # Simulate the rater returning a completed sheet.
    design_dir = next((tmp_path / "studio" / "design").iterdir())
    sheet = pd.read_csv(design_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    rater = pd.DataFrame({"trace_id": sheet["trace_id"], "rater_label": "1"})
    code, data = _upload(base, "rater_a", "sheet.csv", rater.to_csv(index=False).encode())
    assert code == 200

    code, data = _json(base, "api/ingest", {})
    assert code == 200, data
    assert data["state"]["labels"]["has_look"] is True
    assert data["state"]["labels"]["looks"] == 2
    assert data["state"]["labels"]["n_labels"] == 8
    assert data["state"]["ingest_report"]

    code, data = _json(
        base,
        "api/certify",
        {"method": "sequential", "budget": 0.99, "delta": 0.1, "looks": 2},
    )
    assert code == 200, data
    result = data["result"]
    assert result["method"] == "sequential_cp" and result["certified"] is True
    assert result["n_retained"] == 13
    assert set(result["links"]) == {"certificate", "summary", "keep", "proof"}
    assert "## Sequential looks" in result["markdown"]

    code, proof_bytes, headers = _raw(base, result["links"]["proof"])
    assert code == 200
    assert "attachment" in headers["Content-Disposition"]
    with zipfile.ZipFile(io.BytesIO(proof_bytes)) as archive:
        assert "judge_labels.csv" in archive.namelist()
        assert "manifest.json" in archive.namelist()

    code, verify = _json(base, "api/verify", {"use": "current"})
    assert code == 200 and verify["ok"] is True, verify
    assert verify["method"] == "sequential_cp"
    assert verify["n_retained"] == 13
    assert any("stopped at look" in note for note in verify["notes"])

    # Verify an uploaded copy, then an altered copy.
    code, data = _upload(base, "proof", "proof.assay", proof_bytes)
    assert code == 200 and data["state"]["proof_upload"] is True
    code, verify = _json(base, "api/verify", {"use": "upload"})
    assert code == 200 and verify["ok"] is True

    members = {}
    with zipfile.ZipFile(io.BytesIO(proof_bytes)) as archive:
        for name in archive.namelist():
            members[name] = archive.read(name)
    members["labels.csv"] = members["labels.csv"].replace(b",1,", b",0,", 1)
    bad_buffer = io.BytesIO()
    with zipfile.ZipFile(bad_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    code, data = _upload(base, "proof", "bad.assay", bad_buffer.getvalue())
    assert code == 200
    code, verify = _json(base, "api/verify", {"use": "upload"})
    assert code == 200 and verify["ok"] is False
    assert any("SHA-256" in problem for problem in verify["problems"])

    assert (tmp_path / "studio" / "results").exists()
    code, data = _json(base, "api/reset", {})
    assert code == 200
    assert data["state"]["corpus"] is None and data["state"]["result"] is None
    assert data["state"]["labels"] is None


def test_studio_reports_errors_and_keeps_files_local(studio):
    server, tmp_path = studio
    base = server.url

    code, data = _json(base, "api/design", {"n": 5})
    assert code == 400 and "load a corpus first" in data["error"]
    code, data = _json(base, "api/report")
    assert code == 400 and "load a corpus first" in data["error"]
    code, data = _json(base, "api/certify", {"method": "certified"})
    assert code == 400 and "load a corpus first" in data["error"]
    code, data = _json(base, "api/verify", {"use": "current"})
    assert code == 400 and "certify a result first" in data["error"]
    code, data = _json(base, "api/verify", {"use": "upload"})
    assert code == 400 and "upload a proof.assay" in data["error"]

    code, data = _upload(base, "bogus", "x.csv", b"a")
    assert code == 400 and "unknown upload kind" in data["error"]
    code, data = _upload(base, "corpus", "empty.csv", b"")
    assert code == 400 and "empty" in data["error"]
    code, data = _upload(base, "corpus", "bad.csv", b"foo,bar\n1,2\n")
    assert code == 400
    state = server.state
    assert state.corpus is None
    assert state.raw_columns == ["foo", "bar"]
    assert state.columns["prompt_id"] is None

    code, data = _upload(base, "corpus", "../../evil.csv", _aliased_corpus_bytes())
    assert code == 200
    corpus_path = server.state.corpus_path.resolve()
    assert corpus_path.is_relative_to((tmp_path / "studio").resolve())
    assert corpus_path.name.endswith("evil.csv")

    code, data = _upload(base, "rater_a", "sheet.csv", b"trace_id,rater_label\nx,1\n")
    assert code == 200
    code, data = _json(base, "api/ingest", {})
    assert code == 400 and "draw an audit design first" in data["error"]

    code, body, _ = _raw(base, "/download/not-a-token")
    assert code == 404 and "download not found" in json.loads(body)["error"]
    code, body, _ = _raw(base, "/api/nope")
    assert code == 404


def test_studio_twostage_pilot_flow(studio):
    server, tmp_path = studio
    base = server.url
    code, data = _upload(base, "corpus", "corpus.csv", _aliased_corpus_bytes())
    assert code == 200

    corpus = server.state.corpus
    # One pilot label per stratum, all correct, enough for the plugin rule to keep all.
    accepted = corpus.accepted.copy()
    accepted["stratum_key"] = (
        accepted["K"].astype(int).astype(str) + "|" + accepted["S"].astype(int).astype(str)
    )
    pilot_ids = [
        group["trace_id"].astype(str).iloc[0]
        for _, group in accepted.groupby("stratum_key", sort=False)
    ]
    pilot = pd.DataFrame({"trace_id": pilot_ids, "gold": 1})
    code, data = _upload(
        base, "pilot_labels", "pilot.csv", pilot.to_csv(index=False).encode()
    )
    assert code == 200 and data["state"]["pilot_labels"] is True

    code, data = _json(
        base,
        "api/design",
        {
            "n": 6,
            "allocation": "equal",
            "seed": 4,
            "budget": 0.99,
            "for_cert": True,
        },
    )
    assert code == 200, data
    design = data["state"]["design"]
    assert design["stage"] == "certification" and design["n_sampled"] == 6

    design_dir = sorted((tmp_path / "studio" / "design").iterdir())[-1]
    sheet = pd.read_csv(design_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    rater = pd.DataFrame({"trace_id": sheet["trace_id"], "rater_label": "1"})
    code, data = _upload(base, "rater_a", "cert.csv", rater.to_csv(index=False).encode())
    assert code == 200
    code, data = _json(base, "api/ingest", {})
    assert code == 200, data
    code, data = _json(
        base,
        "api/certify",
        {"method": "twostage", "budget": 0.99, "delta": 0.1},
    )
    assert code == 200, data
    result = data["result"]
    assert result["method"] == "twostage_cp"
    code, proof_bytes, _ = _raw(base, result["links"]["proof"])
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(proof_bytes)) as archive:
        assert "pilot_labels.csv" in archive.namelist()
    code, verify = _json(base, "api/verify", {"use": "current"})
    assert code == 200 and verify["ok"] is True, verify
