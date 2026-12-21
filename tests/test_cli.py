import json

import pandas as pd
import pytest

from assay._version import __version__
from assay.cli import main
from conftest import standard_prompts, traces_from_prompts


def _fill(sheet_path, key_path, fill_value):
    """Write a completed rater sheet using the private key, the way a rater would."""
    sheet = pd.read_csv(sheet_path, dtype={"trace_id": str}, keep_default_na=False)
    key = pd.read_csv(key_path, dtype={"trace_id": str, "blind_id": str})
    lookup = dict(zip(key["blind_id"], key["trace_id"]))
    out = pd.DataFrame({"trace_id": sheet["trace_id"]})
    out["rater_label"] = [fill_value(lookup[blind]) for blind in sheet["trace_id"]]
    filled = sheet_path.parent / "filled.csv"
    out.to_csv(filled, index=False)
    return filled


def test_version_and_argument_errors(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert f"assay {__version__}" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        main(["frobnicate"])
    assert exc.value.code == 2


def test_missing_corpus_is_reported_with_exit_code_2(tmp_path, capsys):
    code = main(["report", str(tmp_path / "nope.csv")])
    captured = capsys.readouterr()
    assert code == 2
    assert "assay: error:" in captured.err and "not found" in captured.err
    assert captured.out == ""


def test_report_design_ingest_certify_verify_roundtrip(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(corpus_path, index=False)

    assert main(["report", str(corpus_path), "--out", str(tmp_path / "report.md")]) == 0
    assert "Wrote report to" in capsys.readouterr().out
    report_md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert report_md.startswith("# Assay report")
    assert "## Sensitivity without labels" in report_md

    design_dir = tmp_path / "design"
    assert main(["design", str(corpus_path), "--n", "6", "--seed", "1", "--out", str(design_dir)]) == 0
    out = capsys.readouterr().out
    assert "Wrote 6 sampled labels" in out and "stage: audit" in out
    assert "Keep key.csv private" in out
    for name in ("sheet.csv", "key.csv", "design.json", "RATER_INSTRUCTIONS.md"):
        assert (design_dir / name).exists()
    responses = sorted((design_dir / "responses").glob("*.txt"))
    assert len(responses) == 6
    design_meta = json.loads((design_dir / "design.json").read_text(encoding="utf-8"))
    assert design_meta["n_sampled"] == 6 and design_meta["blinded"] is True

    filled = _fill(design_dir / "sheet.csv", design_dir / "key.csv", lambda tid: 1)
    labels_path = tmp_path / "labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(design_dir / "key.csv"),
                "--rater-a",
                str(filled),
                "--out",
                str(labels_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Audit ingestion report" in out
    assert "Wrote 6 resolved labels" in out
    labels = pd.read_csv(labels_path)
    assert len(labels) == 6 and set(labels.columns) == {"trace_id", "gold", "source"}
    assert (labels["gold"] == 1).all()

    with_labels = tmp_path / "report_audit.md"
    assert (
        main(
            [
                "report",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--budget",
                "0.99",
                "--out",
                str(with_labels),
            ]
        )
        == 0
    )
    capsys.readouterr()
    text = with_labels.read_text(encoding="utf-8")
    assert "## Audit" in text and "Certified rule: keep S>=1" in text

    cert_dir = tmp_path / "cert"
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--budget",
                "0.99",
                "--out",
                str(cert_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Certificate:" in out and "Keep list:" in out
    cert = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["method"] == "oneshot_cp" and cert["certified"] is True
    assert (cert_dir / "certificate.md").exists() and (cert_dir / "keep.csv").exists()
    keep = pd.read_csv(cert_dir / "keep.csv")
    assert int(keep["keep"].sum()) == 13

    assert (
        main(
            [
                "verify",
                str(cert_dir / "certificate.json"),
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--keep",
                str(cert_dir / "keep.csv"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("VALID")
    assert "method: oneshot_cp" in out
    assert "retained: 13 traces (100.0%)" in out

    # tampering with the claimed bound is caught
    tampered = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    tampered["decision"]["risk_upper_bound"] = 0.001
    tampered_path = cert_dir / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert (
        main(
            [
                "verify",
                str(tampered_path),
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--keep",
                str(cert_dir / "keep.csv"),
            ]
        )
        == 1
    )
    out = capsys.readouterr().out
    assert out.startswith("INVALID")

    # twostage needs pilot labels
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--method",
                "twostage",
                "--out",
                str(tmp_path / "bad_ts"),
            ]
        )
        == 2
    )
    assert "--pilot-labels" in capsys.readouterr().err
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "2",
                "--for-cert",
                "--budget",
                "0.99",
                "--out",
                str(tmp_path / "bad_design"),
            ]
        )
        == 2
    )
    assert "--pilot-labels" in capsys.readouterr().err


def test_twostage_cli_flow(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(corpus_path, index=False)
    # one correct pilot label from each of the four accepted strata
    pilot_path = tmp_path / "pilot.csv"
    pd.DataFrame({"trace_id": ["c0#0", "b0#0", "a0#0", "d0#0"], "gold": [1, 1, 1, 1]}).to_csv(
        pilot_path, index=False
    )

    cert_design = tmp_path / "cert_design"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "9",
                "--seed",
                "0",
                "--for-cert",
                "--pilot-labels",
                str(pilot_path),
                "--budget",
                "0.99",
                "--out",
                str(cert_design),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Wrote 9 sampled labels" in out and "stage: certification" in out
    meta = json.loads((cert_design / "design.json").read_text(encoding="utf-8"))
    assert meta["stage"] == "certification"
    assert meta["excluded_trace_ids"] == 4
    assert sorted(meta["pilot_retained"]) == ["K=1,S=1", "K=2,S=1", "K=2,S=2", "K=4,S=3"]
    key = pd.read_csv(cert_design / "key.csv", dtype={"trace_id": str})
    assert len(key) == 9
    assert not set(key["trace_id"]) & {"c0#0", "b0#0", "a0#0", "d0#0"}

    filled = _fill(cert_design / "sheet.csv", cert_design / "key.csv", lambda tid: 1)
    cert_labels = tmp_path / "cert_labels.csv"
    assert main(["ingest", "--key", str(cert_design / "key.csv"), "--rater-a", str(filled), "--out", str(cert_labels)]) == 0
    capsys.readouterr()

    out_dir = tmp_path / "ts_cert"
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(cert_labels),
                "--pilot-labels",
                str(pilot_path),
                "--method",
                "twostage",
                "--budget",
                "0.99",
                "--out",
                str(out_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    cert = json.loads((out_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["method"] == "twostage_cp" and cert["certified"] is True
    assert [s["pilot_n_audited"] for s in cert["strata"]] == [1, 1, 1, 1]
    assert (out_dir / "keep.csv").exists()

    assert (
        main(
            [
                "verify",
                str(out_dir / "certificate.json"),
                str(corpus_path),
                "--labels",
                str(cert_labels),
                "--pilot-labels",
                str(pilot_path),
                "--keep",
                str(out_dir / "keep.csv"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("VALID") and "method: twostage_cp" in out


def test_plan_convert_and_plugin_cli(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(corpus_path, index=False)

    plan_md = tmp_path / "plan.md"
    assert (
        main(
            [
                "plan",
                str(corpus_path),
                "--assume-risk",
                "0.02",
                "--sizes",
                "6,12",
                "--replicates",
                "20",
                "--method",
                "twostage",
                "--out",
                str(plan_md),
            ]
        )
        == 0
    )
    assert "Wrote plan to" in capsys.readouterr().out
    assert "# Audit size plan" in plan_md.read_text(encoding="utf-8")

    assert main(["plan", str(corpus_path)]) == 2
    assert "exactly one of --labels" in capsys.readouterr().err
    assert main(["plan", str(corpus_path), "--assume-risk", "0.02", "--sizes", "ten"]) == 2
    assert "comma separated list of integers" in capsys.readouterr().err
    assert main(["plan", str(corpus_path), "--assume-risk", "0.02", "--sizes", "10,20"]) == 2
    assert "exceeds" in capsys.readouterr().err

    raw = pd.DataFrame(
        {
            "uuid": ["u1", "u2"],
            "problem": ["p1", "p2"],
            "answer": ["1", "2"],
            "generations": [["g10", "g11"], ["g20", "g21"]],
            "correctness_math_verify": [[True, False], [False, False]],
            "correctness_llama": [[False, False], [True, False]],
        }
    )
    raw_path = tmp_path / "raw.parquet"
    raw.to_parquet(raw_path, index=False)
    traces_path = tmp_path / "traces.csv"
    assert (
        main(["convert", "--format", "openr1", "--input", str(raw_path), "--out", str(traces_path)])
        == 0
    )
    out = capsys.readouterr().out
    assert "Wrote 4 traces from 2 prompts" in out and "2 accepted by the verifier, 50.0%" in out
    converted = pd.read_csv(traces_path)
    assert converted["trace_id"].tolist() == ["u1#0", "u1#1", "u2#0", "u2#1"]

    labels_path = tmp_path / "labels.csv"
    pd.DataFrame({"trace_id": ["u1#0", "u2#0"], "gold": [1, 0]}).to_csv(labels_path, index=False)
    plugin_dir = tmp_path / "plugin"
    assert (
        main(
            [
                "certify",
                str(traces_path),
                "--labels",
                str(labels_path),
                "--method",
                "plugin",
                "--out",
                str(plugin_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "no risk guarantee" in out.lower()
    plugin_cert = json.loads((plugin_dir / "certificate.json").read_text(encoding="utf-8"))
    assert plugin_cert["method"] == "plugin" and plugin_cert["certified"] is None
    assert any("point estimates" in w for w in plugin_cert["warnings"])

    assert (
        main(
            [
                "verify",
                str(plugin_dir / "certificate.json"),
                str(traces_path),
                "--labels",
                str(labels_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("VALID") and "no guarantee claimed (plugin method)" in out


def test_cli_seeded_design_and_ingest(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(corpus_path, index=False)
    seed_rows = [
        {
            "problem": f"seed problem {i}",
            "response": f"seed response {i}",
            "gold": 0 if i < 5 else 1,
        }
        for i in range(10)
    ]
    seeds_path = tmp_path / "seeds.csv"
    pd.DataFrame(seed_rows).to_csv(seeds_path, index=False)

    design_dir = tmp_path / "seeded_design"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "6",
                "--seed",
                "1",
                "--seed-items",
                str(seeds_path),
                "--n-seeds",
                "4",
                "--out",
                str(design_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Wrote 6 sampled labels" in out
    assert "Planted 4 seeded check items" in out and "the sheet has 10 rows in total" in out
    sheet = pd.read_csv(design_dir / "sheet.csv", dtype={"trace_id": str}, keep_default_na=False)
    assert len(sheet) == 10
    assert "is_seed" not in sheet.columns and "seed_gold" not in sheet.columns
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    assert len(key) == 10 and int(key["is_seed"].sum()) == 4
    meta = json.loads((design_dir / "design.json").read_text(encoding="utf-8"))
    assert meta["n_sampled"] == 6 and meta["n_seeds"] == 4
    assert meta["seed_planting"]["pool_size"] == 10
    assert len(list((design_dir / "responses").glob("*.txt"))) == 10

    # rater marks everything correct, so the planted wrong seeds are missed
    filled = _fill(design_dir / "sheet.csv", design_dir / "key.csv", lambda tid: 1)
    labels_path = tmp_path / "labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(design_dir / "key.csv"),
                "--rater-a",
                str(filled),
                "--out",
                str(labels_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Items in key: 10 (6 audit items, 4 seeded check items)" in out
    assert "## Seeded rater check" in out
    assert "Wrote 6 resolved labels" in out
    labels = pd.read_csv(labels_path, dtype={"trace_id": str})
    assert len(labels) == 6 and not labels["trace_id"].str.startswith("seed:").any()

    # omitting --n-seeds plants the whole pool
    all_dir = tmp_path / "all_seeds"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "2",
                "--seed-items",
                str(seeds_path),
                "--out",
                str(all_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Planted 10 seeded check items" in out and "the sheet has 12 rows in total" in out

    assert (
        main(["design", str(corpus_path), "--n", "2", "--n-seeds", "4", "--out", str(tmp_path / "x")])
        == 2
    )
    assert "seed_items" in capsys.readouterr().err
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "2",
                "--seed-items",
                str(tmp_path / "nope.csv"),
                "--out",
                str(tmp_path / "x"),
            ]
        )
        == 2
    )
    assert "not found" in capsys.readouterr().err
    bad_seeds = tmp_path / "bad_seeds.csv"
    pd.DataFrame({"problem": ["p"], "gold": [1]}).to_csv(bad_seeds, index=False)
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "2",
                "--seed-items",
                str(bad_seeds),
                "--out",
                str(tmp_path / "x"),
            ]
        )
        == 2
    )
    assert "missing required columns" in capsys.readouterr().err


def test_cli_judge_screened_flow(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(corpus_path, index=False)
    # Clean: K=1,S=1 -> 2, K=2,S=1 -> 1, K=2,S=2 -> 5, K=4,S=3 -> 0.
    flagged = {"d0#0", "d0#1", "d0#2", "b1#1"}
    uncertain = {"a2#1"}
    rows = []
    for row in traces_from_prompts(standard_prompts()).itertuples():
        if not row.verdict:
            continue
        tid = row.trace_id
        if tid in flagged:
            label = 0
        elif tid in uncertain:
            label = "UNCERTAIN"
        else:
            label = 1
        rows.append({"trace_id": tid, "judge_label": label})
    rows.append({"trace_id": "e0#0", "judge_label": 0})
    judge_path = tmp_path / "judge.csv"
    pd.DataFrame(rows).to_csv(judge_path, index=False)

    design_dir = tmp_path / "design"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "8",
                "--seed",
                "1",
                "--judge-labels",
                str(judge_path),
                "--out",
                str(design_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Wrote 8 sampled labels" in out
    assert (
        "Judge screening: 8 of 13 accepted traces marked clean (judge label 1); "
        "5 flagged (1 as UNCERTAIN)." in out
    )
    meta = json.loads((design_dir / "design.json").read_text(encoding="utf-8"))
    assert meta["screening"]["n_clean"] == 8 and meta["screening"]["n_flagged"] == 5
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str})
    assert len(key) == 8
    assert not set(key["trace_id"]) & (flagged | uncertain)

    filled = _fill(design_dir / "sheet.csv", design_dir / "key.csv", lambda tid: 1)
    labels_path = tmp_path / "labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(design_dir / "key.csv"),
                "--rater-a",
                str(filled),
                "--out",
                str(labels_path),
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
                "--judge-labels",
                str(judge_path),
                "--budget",
                "0.1",
                "--out",
                str(cert_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    cert = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["certified"] is True and "screening" in cert
    assert cert["decision"]["n_retained"] == 8
    assert cert["decision"]["fraction_retained"] == pytest.approx(8 / 13)
    keep = pd.read_csv(cert_dir / "keep.csv", dtype={"trace_id": str})
    assert len(keep) == 13 and int(keep["keep"].sum()) == 8
    assert (keep.loc[keep["trace_id"].isin(flagged | uncertain), "keep"] == 0).all()

    base_verify = [
        "verify",
        str(cert_dir / "certificate.json"),
        str(corpus_path),
        "--labels",
        str(labels_path),
        "--keep",
        str(cert_dir / "keep.csv"),
    ]
    assert main(base_verify + ["--judge-labels", str(judge_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("VALID") and "judge-screened" in out
    assert main(base_verify) == 1
    out = capsys.readouterr().out
    assert out.startswith("INVALID") and "judge_labels" in out

    altered = pd.read_csv(judge_path)
    altered.loc[0, "judge_label"] = "0"
    altered_path = tmp_path / "judge_altered.csv"
    altered.to_csv(altered_path, index=False)
    assert main(base_verify + ["--judge-labels", str(altered_path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("INVALID") and "judge_labels" in out

    report_md = tmp_path / "report.md"
    assert (
        main(
            [
                "report",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--judge-labels",
                str(judge_path),
                "--budget",
                "0.1",
                "--out",
                str(report_md),
            ]
        )
        == 0
    )
    capsys.readouterr()
    text = report_md.read_text(encoding="utf-8")
    assert "## Judge screening" in text
    assert "judge-clean accepted traces" in text

    # labels on a judge-flagged trace are rejected with a clear message
    bad_labels = tmp_path / "bad_labels.csv"
    pd.DataFrame({"trace_id": ["d0#0"], "gold": [1]}).to_csv(bad_labels, index=False)
    assert (
        main(
            [
                "report",
                str(corpus_path),
                "--labels",
                str(bad_labels),
                "--judge-labels",
                str(judge_path),
                "--out",
                str(tmp_path / "bad_report.md"),
            ]
        )
        == 2
    )
    assert "judge did not mark clean" in capsys.readouterr().err

    plan_md = tmp_path / "plan.md"
    assert (
        main(
            [
                "plan",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--judge-labels",
                str(judge_path),
                "--budget",
                "0.2",
                "--sizes",
                "4,8",
                "--replicates",
                "10",
                "--out",
                str(plan_md),
            ]
        )
        == 0
    )
    capsys.readouterr()
    plan_text = plan_md.read_text(encoding="utf-8")
    assert "Judge screening:" in plan_text and "judge-clean counts" in plan_text

    # A two-stage certification design also draws only from the clean pool.
    pilot_path = tmp_path / "pilot.csv"
    pd.DataFrame(
        {"trace_id": ["c0#0", "b0#0", "a0#0"], "gold": [1, 1, 1]}
    ).to_csv(pilot_path, index=False)
    cert_design = tmp_path / "cert_design"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "4",
                "--seed",
                "0",
                "--for-cert",
                "--pilot-labels",
                str(pilot_path),
                "--judge-labels",
                str(judge_path),
                "--budget",
                "0.99",
                "--out",
                str(cert_design),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "stage: certification" in out and "Judge screening:" in out
    cert_meta = json.loads((cert_design / "design.json").read_text(encoding="utf-8"))
    assert cert_meta["screening"]["n_clean"] == 8
    assert sorted(cert_meta["pilot_retained"]) == ["K=1,S=1", "K=2,S=1", "K=2,S=2"]
    cert_key = pd.read_csv(cert_design / "key.csv", dtype={"trace_id": str})
    assert len(cert_key) == 4
    assert not set(cert_key["trace_id"]) & ({"c0#0", "b0#0", "a0#0"} | flagged | uncertain)
    cert_filled = _fill(cert_design / "sheet.csv", cert_design / "key.csv", lambda tid: 1)
    cert_labels = tmp_path / "cert_labels.csv"
    assert (
        main(
            [
                "ingest",
                "--key",
                str(cert_design / "key.csv"),
                "--rater-a",
                str(cert_filled),
                "--out",
                str(cert_labels),
            ]
        )
        == 0
    )
    capsys.readouterr()
    ts_dir = tmp_path / "ts_cert"
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(cert_labels),
                "--pilot-labels",
                str(pilot_path),
                "--method",
                "twostage",
                "--judge-labels",
                str(judge_path),
                "--budget",
                "0.99",
                "--out",
                str(ts_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    ts_cert = json.loads((ts_dir / "certificate.json").read_text(encoding="utf-8"))
    assert ts_cert["method"] == "twostage_cp" and ts_cert["certified"] is True
    assert ts_cert["screening"]["n_clean"] == 8
    assert (
        main(
            [
                "verify",
                str(ts_dir / "certificate.json"),
                str(corpus_path),
                "--labels",
                str(cert_labels),
                "--pilot-labels",
                str(pilot_path),
                "--judge-labels",
                str(judge_path),
                "--keep",
                str(ts_dir / "keep.csv"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("VALID") and "method: twostage_cp" in out


def test_cli_verify_reports_invalid_json_certificate(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main(["verify", str(bad), "missing.parquet", "--labels", "missing.csv"]) == 2
    err = capsys.readouterr().err
    assert "certificate is not valid JSON" in err
    assert "bad.json" in err


def test_cli_design_require_full_sample_fails_without_writing(tmp_path, capsys):
    corpus_path = tmp_path / "corpus.csv"
    pd.DataFrame(
        [
            {"trace_id": "t1", "prompt_id": "p1", "verdict": 1, "K": 1, "S": 1, "problem": "q1", "response": "r1"},
            {"trace_id": "t2", "prompt_id": "p2", "verdict": 1, "K": 1, "S": 1, "problem": "q2", "response": "r2"},
        ]
    ).to_csv(corpus_path, index=False)
    out = tmp_path / "audit"
    assert main(["design", str(corpus_path), "--n", "5", "--seed", "0", "--require-full-sample", "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "only 2 of 5 requested labels could be sampled" in err
    assert not out.exists()
