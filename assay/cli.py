"""Command line interface for Assay."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from assay._version import __version__
from assay.adapters import convert_openr1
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
    verify_certificate,
    write_certificate,
)
from assay.corpus import CorpusError, load_corpus, read_table, stratum_label
from assay.format import num, pct, table
from assay.plan import pilot_assumed_risks, plan_audit, plan_markdown
from assay.proof import PROOF_FILENAME, verify_proof_pack, write_proof_pack
from assay.recheck import design_recheck
from assay.report import build_report
from assay.studio import serve


def _add_corpus_args(parser: argparse.ArgumentParser, *, corpus_required: bool = True) -> None:
    parser.add_argument(
        "corpus",
        nargs=None if corpus_required else "?",
        help="trace table: parquet, csv, tsv, jsonl, or json",
    )
    parser.add_argument("--prompt-col", default="prompt_id", help="column with the prompt id")
    parser.add_argument(
        "--trace-col",
        default="trace_id",
        help="column with the trace id; ids are generated from the prompt id and trace position if absent",
    )
    parser.add_argument("--verdict-col", default="verdict", help="column with the binary verifier verdict")
    parser.add_argument("--group-col", default=None, help="optional column to cross with (K, S), such as source")
    parser.add_argument("--problem-col", default="problem", help="optional text column for audit sheets")
    parser.add_argument("--reference-col", default="reference", help="optional reference answer column")
    parser.add_argument("--response-col", default="response", help="optional response text column")
    parser.add_argument(
        "--auto-columns",
        action="store_true",
        help="detect common column aliases (question, answer, source, uuid, ...) when a named column is absent",
    )


def _load_corpus(args):
    return load_corpus(
        args.corpus,
        prompt_col=args.prompt_col,
        trace_col=args.trace_col,
        verdict_col=args.verdict_col,
        group_col=args.group_col,
        problem_col=args.problem_col,
        reference_col=args.reference_col,
        response_col=args.response_col,
        auto_columns=getattr(args, "auto_columns", False),
    )


def _load_judge_labels(args):
    return read_table(args.judge_labels) if getattr(args, "judge_labels", None) else None


def cmd_report(args) -> int:
    corpus = _load_corpus(args)
    labels = load_labels(args.labels) if args.labels else None
    judge_labels = _load_judge_labels(args)
    text = build_report(
        corpus,
        labels,
        budget=args.budget,
        delta=args.delta,
        rule=args.rule,
        simultaneous=args.simultaneous,
        judge_labels=judge_labels,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote report to {args.out}")
    else:
        print(text, end="")
    return 0


def cmd_design(args) -> int:
    corpus = _load_corpus(args)
    judge_labels = _load_judge_labels(args)
    target_keys = None
    exclude = None
    extra = None
    stage = "audit"
    if args.for_cert:
        if not args.pilot_labels:
            raise AuditError("--for-cert needs --pilot-labels so the pilot rule can be recomputed")
        pilot = load_labels(args.pilot_labels)
        pilot_result = run_oneshot(
            corpus,
            pilot,
            budget=args.budget,
            delta=0.1,
            rule=args.rule,
            method="plugin",
            judge_labels=judge_labels,
        )
        mask = pilot_result.choice["mask"]
        target_keys = [pilot_result.counts.keys[i] for i in np.flatnonzero(mask)]
        if not target_keys:
            raise AuditError(
                f"the pilot rule retained nothing at budget {pct(args.budget)}; there is nothing to certify"
            )
        exclude = set(pilot["trace_id"].astype(str))
        stage = "certification"
        extra = {
            "stage": "certification",
            "pilot_labels_digest": labels_digest(pilot),
            "pilot_rule": pilot_result.choice["rule"],
            "pilot_retained": [stratum_label(k) for k in target_keys],
            "pilot_budget": args.budget,
        }
    elif args.pilot_labels:
        raise AuditError("--pilot-labels is only used together with --for-cert")

    seed_items = read_table(args.seed_items) if args.seed_items else None
    design = design_audit(
        corpus,
        args.n,
        allocation=args.allocation,
        seed=args.seed,
        response_tail_chars=args.response_tail,
        target_keys=target_keys,
        exclude_trace_ids=exclude,
        stage=stage,
        extra_meta=extra,
        seed_items=seed_items,
        n_seeds=args.n_seeds,
        judge_labels=judge_labels,
        looks=args.looks,
    )
    paths = write_design(design, args.out)
    print(
        f"Wrote {design.meta['n_sampled']} sampled labels to {args.out} "
        f"(stage: {design.meta['stage']}, allocation: {args.allocation}, seed: {args.seed})."
    )
    for warning in design.meta.get("warnings", []):
        print(f"WARNING: {warning}")
    screening = design.meta.get("screening")
    if screening:
        print(
            f"Judge screening: {screening['n_clean']:,} of {screening['n_accepted']:,} accepted "
            f"traces marked clean (judge label 1); {screening['n_flagged']:,} flagged "
            f"({screening['n_uncertain']:,} as UNCERTAIN)."
        )
    if design.meta.get("n_seeds"):
        planting = design.meta.get("seed_planting", {})
        print(
            f"Planted {design.meta['n_seeds']} seeded check items with known labels "
            f"({planting.get('n_correct', 0)} correct, {planting.get('n_wrong', 0)} wrong); "
            f"the sheet has {len(design.sheet)} rows in total."
        )
    if design.meta.get("looks"):
        print(
            f"Sequential audit: {design.meta['looks']} pre-registered look(s); "
            "the private key carries the look assignment for `assay ingest`."
        )
    print("")
    print("Give the rater sheet.csv, the responses folder, and RATER_INSTRUCTIONS.md to the rater.")
    print("A single-file offline rater app is also written to rater.html; it exports sheet.csv.")
    print("Keep key.csv private; it is only needed for `assay ingest`.")
    print("")
    sampled = design.key["stratum"].value_counts().to_dict()
    rows = []
    for s in design.meta["strata"]:
        rows.append(
            [
                f"`{s['stratum']}`",
                f"{s['weight']:,}",
                s["available_traces"],
                s["allocated"],
                sampled.get(s["stratum"], 0),
            ]
        )
    print(table(["Stratum", "Weight", "Available traces", "Allocated", "Sampled"], rows))
    print("")
    print(f"Sheet: {paths['sheet']}")
    print(f"Key: {paths['key']}")
    return 0


def cmd_recheck(args) -> int:
    labels = load_labels(args.labels)
    design = design_recheck(
        args.design,
        labels,
        args.n,
        allocation=args.allocation,
        seed=args.seed,
        response_tail_chars=args.response_tail,
    )
    paths = write_design(design, args.out)
    print(
        f"Wrote {design.meta['n_sampled']} recheck labels to {args.out} "
        f"(source design: {args.design}, allocation: {args.allocation}, seed: {args.seed})."
    )
    for warning in design.meta.get("warnings", []):
        print(f"WARNING: {warning}")
    print("")
    print("Give the recheck sheet.csv, the responses folder, and RATER_INSTRUCTIONS.md to the rater.")
    print("A single-file offline rater app is also written to rater.html; it exports sheet.csv.")
    print("Keep key.csv private; it is only needed for `assay ingest`.")
    print("")
    rows = []
    for s in design.meta["strata"]:
        rows.append(
            [
                f"`{s['stratum']}`",
                f"{s['audit_labels']:,}",
                str(s["allocated"]),
                str(s["sampled"]),
            ]
        )
    print(table(["Stratum", "Audited labels", "Allocated", "Sampled"], rows))
    print("")
    print(f"Sheet: {paths['sheet']}")
    print(f"Key: {paths['key']}")
    return 0


def cmd_ingest(args) -> int:
    key = read_table(args.key)
    rater_a = read_table(args.rater_a)
    rater_b = read_table(args.rater_b) if args.rater_b else None
    adjudication = read_table(args.adjudication) if args.adjudication else None
    result = ingest_labels(
        key,
        rater_a,
        rater_b,
        adjudication,
        uncertain_as=args.uncertain_as,
        allow_unresolved=args.allow_unresolved,
    )
    path = write_labels(result.labels, args.out)
    print(ingest_report_markdown(result.report), end="")
    print("")
    print(f"Wrote {len(result.labels)} resolved labels to {path}")
    return 0


def cmd_certify(args) -> int:
    corpus = _load_corpus(args)
    labels = load_labels(args.labels)
    judge_labels = _load_judge_labels(args)
    recheck_labels = load_labels(args.recheck_labels) if args.recheck_labels else None
    if recheck_labels is not None and args.method not in ("certified", "sequential"):
        raise AuditError(
            "--recheck-labels is only supported with --method certified or --method sequential"
        )
    pilot = None
    if args.method == "twostage":
        if not args.pilot_labels:
            raise AuditError("--method twostage needs --pilot-labels (the pilot sample that picks the rule)")
        pilot = load_labels(args.pilot_labels)
        result = run_twostage(
            corpus,
            pilot,
            labels,
            budget=args.budget,
            delta=args.delta,
            rule=args.rule,
            judge_labels=judge_labels,
        )
    elif args.method == "sequential":
        if args.pilot_labels:
            raise AuditError("--pilot-labels is only used with --method twostage")
        looks = args.looks
        if looks is None:
            if "look" not in labels.columns:
                raise AuditError(
                    "--method sequential needs --looks and labels with a look column "
                    "(draw the design with `assay design --looks`)"
                )
            looks = int(labels["look"].max())
        result = run_sequential(
            corpus,
            labels,
            looks=looks,
            budget=args.budget,
            delta=args.delta,
            rule=args.rule,
            simultaneous=args.simultaneous,
            judge_labels=judge_labels,
            recheck_labels=recheck_labels,
            recheck_share=args.recheck_share,
        )
    else:
        if args.pilot_labels:
            raise AuditError("--pilot-labels is only used with --method twostage")
        if args.looks is not None:
            raise AuditError("--looks is only used with --method sequential")
        result = run_oneshot(
            corpus,
            labels,
            budget=args.budget,
            delta=args.delta,
            rule=args.rule,
            simultaneous=args.simultaneous,
            method="certified" if args.method == "certified" else "plugin",
            judge_labels=judge_labels,
            recheck_labels=recheck_labels,
            recheck_share=args.recheck_share,
        )
    paths = write_certificate(result.certificate, args.out, result.keep)
    proof = write_proof_pack(
        Path(args.out) / PROOF_FILENAME,
        result.certificate,
        corpus,
        labels,
        pilot_labels=pilot,
        judge_labels=judge_labels,
        keep=result.keep,
        recheck_labels=recheck_labels,
    )
    print(certificate_markdown(result.certificate), end="")
    print("")
    print(f"Certificate: {paths['certificate']}")
    print(f"Summary: {paths['summary']}")
    if "keep" in paths:
        print(f"Keep list: {paths['keep']}")
    print(f"Proof pack: {proof}")
    return 0


def _print_verification(cert: dict, ok: bool, problems: list[str], notes: list[str]) -> int:
    params = cert.get("parameters", {}) if isinstance(cert, dict) else {}
    if ok:
        decision = cert.get("decision", {})
        bound = decision.get("risk_upper_bound")
        budget = params.get("budget")
        print("VALID")
        print(f"  method: {cert.get('method')}")
        print(f"  retained: {int(decision.get('n_retained', 0)):,} traces ({pct(decision.get('fraction_retained'))})")
        if bound is not None and budget is not None:
            print(f"  upper bound: {num(bound)} against budget {num(budget)}")
        elif cert.get("method") == "plugin":
            print("  no guarantee claimed (plugin method)")
        for note in notes:
            print(f"  note: {note}")
        return 0
    print("INVALID")
    for problem in problems:
        print(f"  - {problem}")
    for note in notes:
        print(f"  note: {note}")
    return 1


def cmd_verify(args) -> int:
    cert_path = Path(args.certificate)
    if not cert_path.exists():
        raise CorpusError(f"certificate not found: {cert_path}")
    is_proof = cert_path.suffix.lower() == ".assay"
    if not is_proof and args.corpus is None:
        try:
            is_proof = zipfile.is_zipfile(cert_path)
        except OSError:
            is_proof = False
    if is_proof:
        proof_result = verify_proof_pack(cert_path)
        return _print_verification(
            proof_result.certificate or {},
            proof_result.ok,
            proof_result.problems,
            proof_result.notes,
        )
    if args.corpus is None:
        raise CorpusError(
            "give a corpus table to verify a certificate, or pass a .assay proof pack to verify offline"
        )
    try:
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditError(f"certificate is not valid JSON: {cert_path}: {exc}") from exc
    corpus = _load_corpus(args)
    labels = load_labels(args.labels) if args.labels else None
    pilot = load_labels(args.pilot_labels) if args.pilot_labels else None
    keep = read_table(args.keep) if args.keep else None
    judge_labels = _load_judge_labels(args)
    recheck_labels = load_labels(args.recheck_labels) if args.recheck_labels else None
    result = verify_certificate(
        cert,
        corpus,
        labels,
        pilot_labels=pilot,
        keep=keep,
        judge_labels=judge_labels,
        recheck_labels=recheck_labels,
    )
    return _print_verification(cert, result.ok, result.problems, result.notes)


def cmd_plan(args) -> int:
    corpus = _load_corpus(args)
    judge_labels = _load_judge_labels(args)
    if (args.labels is None) == (args.assume_risk is None):
        raise AuditError("give exactly one of --labels (a pilot audit) or --assume-risk")
    if args.labels:
        tau = pilot_assumed_risks(corpus, load_labels(args.labels), judge_labels=judge_labels)
    else:
        tau = float(args.assume_risk)
    try:
        sizes = [int(part) for part in args.sizes.split(",") if part.strip()]
    except ValueError as exc:
        raise AuditError(f"--sizes must be a comma separated list of integers: {exc}") from exc
    result = plan_audit(
        corpus,
        tau,
        budget=args.budget,
        delta=args.delta,
        sizes=sizes,
        method=args.method,
        allocation=args.allocation,
        pilot_fraction=args.pilot_fraction,
        rule=args.rule,
        replicates=args.replicates,
        target_fraction=args.target_fraction,
        simultaneous=args.simultaneous,
        seed=args.seed,
        judge_labels=judge_labels,
    )
    text = plan_markdown(result)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote plan to {args.out}")
    else:
        print(text, end="")
    return 0


def cmd_convert(args) -> int:
    if args.format != "openr1":
        raise CorpusError(f"unknown format {args.format!r}")
    traces = convert_openr1(args.input, args.out, limit=args.limit)
    n_prompts = traces["prompt_id"].nunique()
    n_accepted = int(traces["verdict"].sum())
    print(
        f"Wrote {len(traces):,} traces from {n_prompts:,} prompts to {args.out} "
        f"({n_accepted:,} accepted by the verifier, {pct(n_accepted / len(traces))})."
    )
    return 0


def cmd_studio(args) -> int:
    serve(
        workdir=args.workdir,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assay",
        description="Assay: measure and bound the error in machine-verified training data.",
    )
    parser.add_argument("--version", action="version", version=f"assay {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("report", help="describe a corpus, and its audit if labels are given")
    _add_corpus_args(p)
    p.add_argument("--labels", help="resolved labels file from `assay ingest`")
    p.add_argument(
        "--judge-labels",
        help="judge labels table (trace_id, judge_label); only accepted traces labeled 1 are audited and retained",
    )
    p.add_argument("--budget", type=float, default=0.05, help="target wrong share in the kept pool (default 0.05)")
    p.add_argument("--delta", type=float, default=0.1, help="1 - confidence (default 0.1, i.e. 90%% confidence)")
    p.add_argument("--rule", choices=["threshold", "ranked"], default="threshold")
    p.add_argument("--simultaneous", choices=["bonferroni", "sidak"], default="bonferroni")
    p.add_argument("--out", help="write the markdown report here instead of printing it")
    p.set_defaults(handler=cmd_report)

    p = sub.add_parser("design", help="draw a blinded audit sample")
    _add_corpus_args(p)
    p.add_argument("--n", type=int, required=True, help="total number of labels to request")
    p.add_argument("--allocation", choices=["equal", "proportional", "sqrt"], default="equal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--response-tail", type=int, default=3000, help="characters of each response to show in the sheet")
    p.add_argument(
        "--seed-items",
        help="table with problem, response, and gold columns to plant as a blinded rater check",
    )
    p.add_argument(
        "--n-seeds",
        type=int,
        help="how many seed items to plant (default: all rows of --seed-items)",
    )
    p.add_argument(
        "--judge-labels",
        help="judge labels table (trace_id, judge_label); sample only accepted traces labeled 1",
    )
    p.add_argument("--out", required=True, help="directory for sheet.csv, key.csv, and responses/")
    p.add_argument("--for-cert", action="store_true", help="draw a certification sample for a pilot rule")
    p.add_argument("--pilot-labels", help="pilot labels file; used with --for-cert")
    p.add_argument("--budget", type=float, default=0.05, help="budget used to pick the pilot rule (with --for-cert)")
    p.add_argument("--rule", choices=["threshold", "ranked"], default="threshold")
    p.add_argument(
        "--looks",
        type=int,
        help="pre-register a group-sequential audit with this many looks; the key gains a look column",
    )
    p.set_defaults(handler=cmd_design)

    p = sub.add_parser("ingest", help="resolve rater sheets into a labels file")
    p.add_argument("--key", required=True, help="key.csv written by `assay design`")
    p.add_argument("--rater-a", required=True, help="completed sheet from rater A")
    p.add_argument("--rater-b", help="completed sheet from rater B")
    p.add_argument("--adjudication", help="CSV with trace_id and adjudicated_label columns")
    p.add_argument(
        "--uncertain-as",
        choices=["wrong", "correct", "exclude"],
        default="wrong",
        help="how to treat UNCERTAIN labels before comparing raters (default wrong, the conservative choice)",
    )
    p.add_argument("--allow-unresolved", action="store_true", help="drop unresolved items instead of failing")
    p.add_argument("--out", required=True, help="path for the resolved labels CSV")
    p.set_defaults(handler=cmd_ingest)

    p = sub.add_parser("recheck", help="draw a blinded recheck sample from audited labels")
    p.add_argument(
        "--design",
        required=True,
        help="original audit design directory containing sheet.csv, key.csv, and responses/",
    )
    p.add_argument("--labels", required=True, help="resolved audit labels to recheck")
    p.add_argument("--n", type=int, required=True, help="number of audited labels to recheck")
    p.add_argument("--allocation", choices=["equal", "proportional", "sqrt"], default="proportional")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--response-tail", type=int, default=3000, help="characters of each response to show in the sheet")
    p.add_argument("--out", required=True, help="directory for the recheck sheet.csv, key.csv, and responses/")
    p.set_defaults(handler=cmd_recheck)

    p = sub.add_parser("certify", help="select a retained set and write a certificate")
    _add_corpus_args(p)
    p.add_argument("--labels", required=True, help="labels file; the certification audit for twostage")
    p.add_argument("--pilot-labels", help="pilot labels file for --method twostage")
    p.add_argument(
        "--judge-labels",
        help="judge labels table (trace_id, judge_label); certificate covers the retained judge-clean pool",
    )
    p.add_argument(
        "--recheck-labels",
        help="recheck labels from `assay recheck` + `assay ingest`; widens bounds for audit label errors",
    )
    p.add_argument(
        "--recheck-share",
        type=float,
        default=0.5,
        help="fraction of delta spent on label-error bounds when --recheck-labels is given (default 0.5)",
    )
    p.add_argument(
        "--method",
        choices=["certified", "twostage", "plugin", "sequential"],
        default="certified",
        help="certified: one audit and simultaneous exact bounds; twostage: pilot picks the rule, fresh audit certifies it; sequential: pre-registered looks with early stopping; plugin: point estimates only",
    )
    p.add_argument("--rule", choices=["threshold", "ranked"], default="threshold")
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--simultaneous", choices=["bonferroni", "sidak"], default="bonferroni")
    p.add_argument(
        "--looks",
        type=int,
        help="number of pre-registered looks for --method sequential (default: the largest look in the labels)",
    )
    p.add_argument("--out", required=True, help="directory for certificate.json, certificate.md, and keep.csv")
    p.set_defaults(handler=cmd_certify)

    p = sub.add_parser(
        "verify",
        help="recompute a certificate from the corpus and labels, or verify a .assay proof pack offline",
    )
    p.add_argument(
        "certificate",
        help="certificate.json written by `assay certify`, or a self-contained proof.assay pack",
    )
    _add_corpus_args(p, corpus_required=False)
    p.add_argument("--labels", help="labels file; the certification audit for twostage")
    p.add_argument("--pilot-labels", help="pilot labels file for a twostage certificate")
    p.add_argument(
        "--judge-labels",
        help="judge labels table (trace_id, judge_label); required when the certificate has a screening block",
    )
    p.add_argument(
        "--recheck-labels",
        help="recheck labels file; required when the certificate has a recheck block",
    )
    p.add_argument("--keep", help="keep.csv to check against the certified selection")
    p.set_defaults(handler=cmd_verify)

    p = sub.add_parser("plan", help="estimate the audit size needed to certify a rule")
    _add_corpus_args(p)
    p.add_argument("--labels", help="pilot labels used as assumed stratum risks")
    p.add_argument(
        "--judge-labels",
        help="judge labels table (trace_id, judge_label); plan the audit over the judge-clean pool",
    )
    p.add_argument("--assume-risk", type=float, help="assume one wrong rate for every stratum")
    p.add_argument("--method", choices=["certified", "twostage"], default="certified")
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--sizes", default="200,400,800", help="comma separated total label counts to simulate")
    p.add_argument("--allocation", choices=["equal", "proportional", "sqrt"], default="equal")
    p.add_argument("--pilot-fraction", type=float, default=1.0 / 3.0, help="pilot share of labels for twostage")
    p.add_argument("--rule", choices=["threshold", "ranked"], default="threshold")
    p.add_argument("--replicates", type=int, default=2000)
    p.add_argument("--target-fraction", type=float, default=0.5, help="kept share the plan should reach")
    p.add_argument("--simultaneous", choices=["bonferroni", "sidak"], default="bonferroni")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the markdown plan here instead of printing it")
    p.set_defaults(handler=cmd_plan)

    p = sub.add_parser("convert", help="convert a dataset layout into Assay's trace table")
    p.add_argument("--format", choices=["openr1"], required=True)
    p.add_argument("--input", required=True, help="OpenR1-Math-220k parquet shard")
    p.add_argument("--out", required=True, help="output trace table (parquet, jsonl, or csv)")
    p.add_argument("--limit", type=int, help="only convert the first N rows (for a quick look)")
    p.set_defaults(handler=cmd_convert)

    p = sub.add_parser("studio", help="open a zero-setup local browser workbench on 127.0.0.1")
    p.add_argument("--workdir", default="assay-studio", help="folder for Studio uploads, designs, and results")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1, local only)")
    p.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free port)")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window automatically")
    p.set_defaults(handler=cmd_studio)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (CorpusError, AuditError, ValueError, FileNotFoundError, KeyError) as exc:
        print(f"assay: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("assay: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
