"""Command line entry point: one subcommand per pipeline step."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

from .db import connect, default_db_path, init_db
from .llm import DEFAULT_MODEL, LLM, ClaudeLLM, LLMError, StubLLM


def _make_llm(args) -> LLM:
    if args.llm == "claude":
        return ClaudeLLM(draft_model=args.judge_model, judge_model=args.judge_model)
    # The stub replays logged responses, so it needs them from the database.
    with connect(args.db) as con:
        replay = dict(con.execute("SELECT prompt, response FROM logs WHERE NOT error").fetchall())
    return StubLLM(replay=replay)


def cmd_demo_data(args) -> int:
    from .sample_data import write_sample_logs

    n = write_sample_logs(args.out, args.n)
    print(f"wrote {n} synthetic log rows to {args.out}")
    return 0


def cmd_ingest(args) -> int:
    from .ingest import ingest_file

    report = ingest_file(args.path, args.db, redact_pii=not args.no_redact)
    print(
        f"read {report.read} rows: {report.inserted} new, {report.duplicates} already loaded, "
        f"{len(report.invalid)} invalid"
    )
    for row, reason in report.invalid[:10]:
        print(f"  row {row}: {reason}")
    if len(report.invalid) > 10:
        print(f"  ... and {len(report.invalid) - 10} more")
    return 0


def cmd_cluster(args) -> int:
    from .cluster import cluster_logs

    clusters = cluster_logs(args.db, k=args.k, max_k=args.max_k)
    print(clusters.round(3).to_string(index=False))
    return 0


def cmd_draft(args) -> int:
    from .draft import draft_cases

    report = draft_cases(args.db, _make_llm(args), limit=args.limit, workers=args.workers)
    print(f"drafted {report.drafted} cases; they are waiting for review")
    for log_id, reason in report.failed:
        print(f"  failed {log_id}: {reason}")
    return 1 if report.failed and not report.drafted else 0


def cmd_approve(args) -> int:
    from .draft import approve_all_drafts

    n = approve_all_drafts(args.db)
    print(f"approved {n} drafts WITHOUT review (demo shortcut; use the Streamlit app for real sets)")
    return 0


def cmd_export(args) -> int:
    from .draft import export_evalset

    n = export_evalset(args.db, args.out)
    print(f"exported {n} approved cases to {args.out}")
    return 0


def cmd_import_evalset(args) -> int:
    from .draft import import_evalset

    report = import_evalset(args.db, args.path)
    print(f"imported {report.imported} approved cases from {args.path}"
          + (f", skipped {report.skipped} already here" if report.skipped else ""))
    return 0


def cmd_score(args) -> int:
    from .score import resume_batch, score_model, start_batch

    system = Path(args.system_file).read_text(encoding="utf-8") if args.system_file else None
    if not args.batch:
        run_id = score_model(
            args.db, _make_llm(args), args.model, system=system, workers=args.workers,
            judge_context=not args.no_judge_context,
        )
        return _print_run(args.db, run_id)

    llm = _make_llm(args)
    run_id = start_batch(args.db, llm, args.model, system=system,
                         judge_context=not args.no_judge_context)
    print(f"submitted batch run {run_id}")
    try:
        finished = resume_batch(args.db, llm, run_id, system=system, wait=not args.no_wait)
    except KeyboardInterrupt:
        finished = False
    except LLMError as exc:  # e.g. the network dropped while checking on the batch
        return _batch_outcome(args, run_id, False, error=exc)
    return _batch_outcome(args, run_id, finished)


def cmd_resume_batch(args) -> int:
    from .score import list_batch_jobs, resume_batch

    if not args.run:
        jobs = list_batch_jobs(args.db)
        print("no batch runs in progress" if jobs.empty else jobs.to_string(index=False))
        return 0
    system = Path(args.system_file).read_text(encoding="utf-8") if args.system_file else None
    try:
        finished = resume_batch(args.db, _make_llm(args), args.run, system=system,
                                wait=not args.no_wait)
    except KeyboardInterrupt:
        finished = False
    except LLMError as exc:
        return _batch_outcome(args, args.run, False, error=exc)
    return _batch_outcome(args, args.run, finished)


def _batch_outcome(args, run_id, finished, error=None) -> int:
    if finished:
        return _print_run(args.db, run_id)
    options = f" --llm {args.llm}"
    if getattr(args, "judge_model", DEFAULT_MODEL) != DEFAULT_MODEL:
        options += f" --judge-model {args.judge_model}"
    if args.system_file:
        options += f" --system-file {args.system_file}"
    hint = f"Continue it later with: evalgen resume-batch --run {run_id}{options}"
    if error is not None:
        print(f"error: {error}\nbatch run {run_id} is kept. {hint}", file=sys.stderr)
        return 2
    print(
        f"batch run {run_id} is still processing (most batches end within an hour, at most 24).\n"
        + hint
    )
    return 3


def _print_run(db, run_id) -> int:
    from .score import list_runs

    run = list_runs(db).set_index("run_id").loc[run_id]
    mean = "n/a" if run.mean_score != run.mean_score else f"{run.mean_score:.2f}"
    print(
        f"run {run_id}: {run.n_cases} cases, pass rate {run.pass_rate:.1%}, "
        f"mean score {mean}, {run.n_errors} errors{_tokens(run)}"
    )
    return 0


def _tokens(run) -> str:
    """', N input / M output tokens' for a run that recorded them, else ''."""
    tin, tout = run.get("input_tokens"), run.get("output_tokens")
    if tin is None or tout is None or tin != tin or tout != tout:  # missing or NaN
        return ""
    return f", {int(tin):,} input / {int(tout):,} output tokens"


def cmd_retry(args) -> int:
    from .score import list_runs, retry_errors

    system = Path(args.system_file).read_text(encoding="utf-8") if args.system_file else None
    retried, still_failing = retry_errors(
        args.db, _make_llm(args), args.run, system=system, workers=args.workers
    )
    if not retried:
        print(f"run {args.run} has no failed cases")
        return 0
    run = list_runs(args.db).set_index("run_id").loc[args.run]
    mean = "n/a" if run.mean_score != run.mean_score else f"{run.mean_score:.2f}"
    print(
        f"retried {retried} cases, {still_failing} still failing. run {args.run}: "
        f"{run.n_cases} cases, pass rate {run.pass_rate:.1%}, mean score {mean}, {run.n_errors} errors"
        f"{_tokens(run)}"
    )
    return 1 if still_failing else 0


def cmd_runs(args) -> int:
    from .score import list_runs

    runs = list_runs(args.db)
    print("no runs yet" if runs.empty else runs.round(3).to_string(index=False))
    return 0


def _probability(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1, e.g. 0.05")
    return value


def cmd_compare(args) -> int:
    from .regress import Thresholds, compare_runs
    from .score import list_runs

    baseline, candidate = args.baseline, args.candidate
    if not (baseline and candidate):
        runs = list_runs(args.db)
        if len(runs) < 2:
            print("need two runs to compare", file=sys.stderr)
            return 2
        candidate = candidate or runs.iloc[0].run_id
        baseline = baseline or runs[runs.run_id != candidate].iloc[0].run_id
    report = compare_runs(
        args.db,
        baseline,
        candidate,
        Thresholds(
            case_drop=args.case_drop,
            cluster_drop=args.cluster_drop,
            pass_rate_drop=args.pass_rate_drop,
            max_regressed_cases=args.max_regressed_cases,
            min_significance=args.min_significance,
        ),
    )
    text = report.to_markdown()
    print(text)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
    return 1 if report.has_regression else 0


def cmd_judge_agreement(args) -> int:
    from .calibrate import compute_agreement

    report = compute_agreement(
        args.db,
        run_id=args.run,
        min_labels=args.min_labels,
        min_pass_agreement=args.min_pass_agreement,
        min_kappa=args.min_kappa,
    )
    text = report.to_markdown()
    print(text)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
    return 0 if report.trustworthy else 1


def cmd_label_sheet(args) -> int:
    from .calibrate import export_label_sheet

    n = export_label_sheet(args.db, args.out, args.run)
    print(f"wrote {n} outputs to {args.out}; fill your_score (1-5), then run: evalgen import-labels {args.out}")
    return 0


def cmd_import_labels(args) -> int:
    from .calibrate import import_label_sheet

    n = import_label_sheet(args.db, args.path, labeler=args.labeler)
    print(f"saved {n} labels from {args.path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalgen", description=__doc__)
    parser.add_argument("--db", default=str(default_db_path()), help="DuckDB file (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    def llm_options(p):
        p.add_argument("--llm", choices=["stub", "claude"], default="stub",
                       help="stub runs offline; claude makes billed API calls (default: stub)")
        p.add_argument("--judge-model", default=DEFAULT_MODEL,
                       help="Claude model for drafting and judging (default: %(default)s)")
        p.add_argument("--workers", type=int, default=4, help="parallel LLM calls")

    p = sub.add_parser("demo-data", help="write synthetic sample logs")
    p.add_argument("--out", default="examples/sample_logs.jsonl")
    p.add_argument("-n", type=int, default=300)
    p.set_defaults(func=cmd_demo_data)

    p = sub.add_parser("ingest", help="01 load a JSONL or CSV log file")
    p.add_argument("path")
    p.add_argument("--no-redact", action="store_true", help="keep emails and long numbers as-is")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("cluster", help="02 cluster prompts and rank clusters by importance")
    p.add_argument("-k", type=int, help="number of clusters (default: chosen by silhouette score)")
    p.add_argument("--max-k", type=int, default=12)
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("draft", help="03 draft expected outputs for the top cases")
    p.add_argument("--limit", type=int, default=30, help="how many new cases to draft")
    llm_options(p)
    p.set_defaults(func=cmd_draft)

    p = sub.add_parser("approve", help="approve all drafts without review (demo only)")
    p.add_argument("--all", action="store_true", required=True)
    p.set_defaults(func=cmd_approve)

    p = sub.add_parser("export", help="write the approved eval set as JSONL")
    p.add_argument("--out", default="evalset.jsonl")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("import-evalset", help="load an exported eval set as approved cases (e.g. in CI)")
    p.add_argument("path")
    p.set_defaults(func=cmd_import_evalset)

    p = sub.add_parser("score", help="04 score a model version against the eval set")
    p.add_argument("--model", required=True, help="model id under test")
    p.add_argument("--system-file", help="file with the system prompt the model runs with")
    p.add_argument("--no-judge-context", action="store_true",
                   help="do not show the system prompt to the judge (it does by default)")
    p.add_argument("--batch", action="store_true",
                   help="score through the Message Batches API: half the price, results "
                        "usually within an hour; the run can be resumed if this stops")
    p.add_argument("--no-wait", action="store_true",
                   help="with --batch, submit and return; finish later with resume-batch")
    llm_options(p)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("resume-batch", help="continue a batch run, or list the ones in progress")
    p.add_argument("--run", help="run id (omit to list batch runs in progress)")
    p.add_argument("--system-file", help="the same system prompt file the run was started with")
    p.add_argument("--no-wait", action="store_true", help="check once and return")
    llm_options(p)
    p.set_defaults(func=cmd_resume_batch)

    p = sub.add_parser("retry", help="score again the cases of a run that failed with an error")
    p.add_argument("--run", required=True, help="run id")
    p.add_argument("--system-file", help="the same system prompt file the run was scored with")
    llm_options(p)
    p.set_defaults(func=cmd_retry)

    p = sub.add_parser("runs", help="list scoring runs")
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("compare", help="05 flag regressions; exits 1 if the candidate regressed")
    p.add_argument("--baseline", help="run id (default: the run before the latest)")
    p.add_argument("--candidate", help="run id (default: the latest run)")
    p.add_argument("--case-drop", type=int, default=2)
    p.add_argument("--cluster-drop", type=float, default=0.5)
    p.add_argument("--pass-rate-drop", type=float, default=0.05)
    p.add_argument("--max-regressed-cases", type=int, default=0)
    p.add_argument(
        "--min-significance", type=_probability, default=None, metavar="ALPHA",
        help="fail only on a pass-rate drop that is also significant at this level "
             "(paired exact McNemar test), e.g. 0.05; regressed cases are still listed",
    )
    p.add_argument("--report", help="also write the report to this markdown file")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser(
        "judge-agreement",
        help="compare human labels with the judge; exits 1 if the judge is not validated",
    )
    p.add_argument("--run", help="only this run (default: every labeled run)")
    p.add_argument("--min-labels", type=int, default=30)
    p.add_argument("--min-pass-agreement", type=float, default=0.85)
    p.add_argument("--min-kappa", type=float, default=0.6)
    p.add_argument("--report", help="also write the report to this markdown file")
    p.set_defaults(func=cmd_judge_agreement)

    p = sub.add_parser("label-sheet", help="write a blind CSV of outputs to score in a spreadsheet")
    p.add_argument("--run", action="append", required=True, help="run id; repeat for several runs")
    p.add_argument("--out", default="label_sheet.csv")
    p.set_defaults(func=cmd_label_sheet)

    p = sub.add_parser("import-labels", help="save the scores filled in a label sheet")
    p.add_argument("path")
    p.add_argument("--labeler", default="", help="your name, stored with each label")
    p.set_defaults(func=cmd_import_labels)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        init_db(args.db)
        return args.func(args)
    except (ValueError, OSError, duckdb.Error, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
