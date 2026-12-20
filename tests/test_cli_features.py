import json
import zipfile

import pandas as pd

from assay.cli import build_parser, main
from conftest import labels_for, standard_prompts, traces_from_prompts


def _corpus_file(tmp_path):
    path = tmp_path / "corpus.csv"
    traces_from_prompts(standard_prompts()).to_csv(path, index=False)
    return path


def _fill_all_one(sheet_path):
    sheet = pd.read_csv(sheet_path, dtype={"trace_id": str}, keep_default_na=False)
    out = pd.DataFrame({"trace_id": sheet["trace_id"], "rater_label": "1"})
    filled = sheet_path.parent / "filled.csv"
    out.to_csv(filled, index=False)
    return filled


def test_cli_design_looks_sequential_certify_and_offline_verify(tmp_path, capsys):
    corpus_path = _corpus_file(tmp_path)
    design_dir = tmp_path / "design"
    assert (
        main(
            [
                "design",
                str(corpus_path),
                "--n",
                "8",
                "--allocation",
                "equal",
                "--seed",
                "2",
                "--looks",
                "2",
                "--out",
                str(design_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Wrote 8 sampled labels" in out
    assert "Sequential audit: 2 pre-registered look(s)" in out
    assert "rater.html" in out
    assert (design_dir / "rater.html").exists()
    key = pd.read_csv(design_dir / "key.csv", dtype={"trace_id": str, "blind_id": str})
    assert "look" in key.columns and key["look"].isin([1, 2]).all()

    filled = _fill_all_one(design_dir / "sheet.csv")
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
    labels = pd.read_csv(labels_path)
    assert "look" in labels.columns and labels["look"].isin([1, 2]).all()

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
                "--looks",
                "2",
                "--budget",
                "0.99",
                "--out",
                str(cert_dir),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Certificate:" in out and "Keep list:" in out and "Proof pack:" in out
    cert = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["method"] == "sequential_cp" and cert["certified"] is True
    assert (cert_dir / "proof.assay").exists()

    # Offline verification of the portable pack needs no corpus or labels file.
    assert main(["verify", str(cert_dir / "proof.assay")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("VALID")
    assert "method: sequential_cp" in out
    assert "retained: 13 traces" in out
    assert "note:" in out

    # A certificate without a corpus is still an error, unlike a proof pack.
    assert main(["verify", str(cert_dir / "certificate.json")]) == 2
    assert "give a corpus table" in capsys.readouterr().err

    # Changing bytes inside the pack without updating the manifest fails cleanly.
    tampered = tmp_path / "tampered.assay"
    with zipfile.ZipFile(cert_dir / "proof.assay") as src, zipfile.ZipFile(
        tampered, "w"
    ) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "labels.csv":
                data = data.replace(b"1", b"0", 1)
            dst.writestr(item, data)
    assert main(["verify", str(tampered)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("INVALID")
    assert "SHA-256" in out


def test_cli_sequential_parameter_errors(tmp_path, capsys):
    corpus_path = _corpus_file(tmp_path)
    assert (
        main(["design", str(corpus_path), "--n", "4", "--looks", "0", "--out", str(tmp_path / "d")])
        == 2
    )
    assert "looks must be positive" in capsys.readouterr().err

    labels_path = tmp_path / "labels.csv"
    pd.DataFrame({"trace_id": ["c0#0"], "gold": [1]}).to_csv(labels_path, index=False)
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--method",
                "sequential",
                "--looks",
                "2",
                "--out",
                str(tmp_path / "c"),
            ]
        )
        == 2
    )
    assert "look column" in capsys.readouterr().err

    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(labels_path),
                "--looks",
                "2",
                "--out",
                str(tmp_path / "c2"),
            ]
        )
        == 2
    )
    assert "--looks is only used with --method sequential" in capsys.readouterr().err


def test_cli_judge_and_twostage_proof_packs_verify_offline(tmp_path, capsys):
    corpus_path = _corpus_file(tmp_path)
    corpus_traces = traces_from_prompts(standard_prompts())
    accepted_ids = corpus_traces.loc[corpus_traces["verdict"], "trace_id"].astype(str).tolist()
    labels = pd.DataFrame({"trace_id": accepted_ids, "gold": 1})
    labels_path = tmp_path / "labels.csv"
    labels.to_csv(labels_path, index=False)

    judge_path = tmp_path / "judge.csv"
    pd.DataFrame({"trace_id": accepted_ids, "judge_label": "1"}).to_csv(judge_path, index=False)
    judge_dir = tmp_path / "judge-cert"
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
                "0.99",
                "--out",
                str(judge_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    cert = json.loads((judge_dir / "certificate.json").read_text(encoding="utf-8"))
    assert "screening" in cert
    assert main(["verify", str(judge_dir / "proof.assay")]) == 0
    assert capsys.readouterr().out.startswith("VALID")

    from assay.corpus import build_corpus

    corpus = build_corpus(corpus_traces)
    full = labels_for(corpus, {})
    split = len(full) // 2
    pilot_path = tmp_path / "pilot.csv"
    cert_labels_path = tmp_path / "cert-labels.csv"
    full.iloc[:split].to_csv(pilot_path, index=False)
    full.iloc[split:].to_csv(cert_labels_path, index=False)
    two_dir = tmp_path / "twostage-cert"
    assert (
        main(
            [
                "certify",
                str(corpus_path),
                "--labels",
                str(cert_labels_path),
                "--pilot-labels",
                str(pilot_path),
                "--method",
                "twostage",
                "--budget",
                "0.99",
                "--out",
                str(two_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    cert = json.loads((two_dir / "certificate.json").read_text(encoding="utf-8"))
    assert cert["method"] == "twostage_cp" and cert["certified"] is True
    assert main(["verify", str(two_dir / "proof.assay")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("VALID") and "method: twostage_cp" in out


def test_studio_command_parser():
    parser = build_parser()
    args = parser.parse_args(["studio"])
    assert args.command == "studio"
    assert args.host == "127.0.0.1" and args.port == 8765
    assert args.workdir == "assay-studio" and args.no_browser is False
    args = parser.parse_args(
        ["studio", "--host", "127.0.0.1", "--port", "0", "--workdir", "x", "--no-browser"]
    )
    assert args.port == 0 and args.workdir == "x" and args.no_browser is True
    assert args.handler.__name__ == "cmd_studio"
