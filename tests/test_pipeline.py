"""Offline tests: the whole pipeline runs against the stub LLM, no API calls."""

import json

import pytest

from evalgen.cluster import cluster_logs, select_candidates
from evalgen.db import connect
from evalgen.draft import (
    approve_all_drafts,
    draft_cases,
    export_evalset,
    load_cases,
    review_case,
)
from evalgen.ingest import ingest_file, redact
from evalgen.llm import LLMError, StubLLM
from evalgen.models import LogRecord
from evalgen.regress import Thresholds, compare_runs
from evalgen.sample_data import write_sample_logs
from evalgen.score import score_model


@pytest.fixture
def db(tmp_path):
    logs = tmp_path / "logs.jsonl"
    write_sample_logs(logs, n=240)
    path = tmp_path / "test.duckdb"
    report = ingest_file(logs, path)
    assert report.inserted == 240 and not report.invalid
    return path


def stub_for(db) -> StubLLM:
    with connect(db) as con:
        replay = dict(con.execute("SELECT prompt, response FROM logs WHERE NOT error").fetchall())
    return StubLLM(replay=replay)


# --- 01 ingest ---------------------------------------------------------------


def test_log_record_aliases_and_feedback():
    rec = LogRecord.model_validate(
        {"id": 7, "input": "hi", "output": "hello", "feedback": "thumbs_down",
         "timestamp": "2026-11-01T10:00:00+02:00"}
    )
    assert (rec.log_id, rec.prompt, rec.response, rec.feedback) == ("7", "hi", "hello", -1)
    assert rec.ts.tzinfo is None and rec.ts.hour == 8


def test_redact():
    text = redact("mail me at jane.doe@example.com or call +1 (555) 010-9999, order 42")
    assert text == "mail me at [EMAIL] or call [NUMBER], order 42"


def test_ingest_skips_bad_rows_and_is_idempotent(tmp_path):
    logs = tmp_path / "logs.jsonl"
    logs.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "a question", "response": "an answer"}),
                json.dumps({"prompt": "   ", "response": "blank prompt"}),
                json.dumps({"response": "no prompt"}),
                "{not json",
            ]
        ),
        encoding="utf-8",
    )
    db = tmp_path / "t.duckdb"
    first = ingest_file(logs, db)
    assert (first.read, first.inserted, len(first.invalid)) == (4, 1, 3)
    second = ingest_file(logs, db)
    assert (second.inserted, second.duplicates) == (0, 1)


def test_ingest_csv(tmp_path):
    csv = tmp_path / "logs.csv"
    csv.write_text("id,prompt,response,feedback\n1,q one,a one,down\n2,q two,a two,\n", encoding="utf-8")
    db = tmp_path / "t.duckdb"
    assert ingest_file(csv, db).inserted == 2
    with connect(db) as con:
        assert con.execute("SELECT feedback FROM logs ORDER BY log_id").fetchall() == [(-1,), (None,)]


# --- 02 cluster --------------------------------------------------------------


def test_clusters_cover_all_logs_and_rank_unhappy_topics_first(db):
    clusters = cluster_logs(db)
    assert 4 <= len(clusters) <= 12
    assert clusters["size"].sum() == 240
    assert clusters["importance"].is_monotonic_decreasing
    # Refunds get the most negative feedback in the sample data, so a refund
    # cluster should lead, and the top half should be unhappier than the bottom.
    assert "refund" in clusters.iloc[0]["label"]
    half = len(clusters) // 2
    assert (
        clusters.head(half)["neg_feedback_rate"].mean()
        > clusters.tail(half)["neg_feedback_rate"].mean()
    )


def test_importance_formula(db):
    c = cluster_logs(db, k=6)
    expected = (
        0.4 * c["size"] / c["size"].max() + 0.4 * c["neg_feedback_rate"] + 0.2 * c["error_rate"]
    )
    assert (c["importance"] - expected).abs().max() < 1e-9


def test_selection_respects_limit_and_covers_every_cluster(db):
    cluster_logs(db, k=6)
    picked = select_candidates(db, limit=18)
    assert len(picked) <= 18
    assert picked["cluster_id"].nunique() == 6
    assert picked["prompt"].str.lower().is_unique
    assert picked["problem"].any()


# --- 03 draft + review -------------------------------------------------------


def test_drafts_need_human_approval(db):
    cluster_logs(db, k=6)
    report = draft_cases(db, stub_for(db), limit=12)
    assert report.drafted == 12
    assert len(load_cases(db, "approved")) == 0

    case_id = load_cases(db, "draft").iloc[0].case_id
    review_case(db, case_id, "approved", "edited answer", ["must mention X", "  "], "checked")
    approved = load_cases(db, "approved")
    assert list(approved.case_id) == [case_id]
    assert approved.iloc[0].expected_output == "edited answer"
    assert json.loads(approved.iloc[0].grading_criteria) == ["must mention X"]

    with pytest.raises(ValueError):
        review_case(db, case_id, "approved", "answer", ["", " "])

    # Drafting again never repeats a log, or a prompt that nearly matches an existing case.
    draft_cases(db, stub_for(db), limit=12)
    cases = load_cases(db)
    assert len(cases) > 12 and cases["log_id"].is_unique
    words = [set(p.lower().split()) for p in cases["prompt"]]
    for i, a in enumerate(words):
        for b in words[i + 1 :]:
            assert len(a & b) / len(a | b) <= 0.6


def test_draft_failures_are_reported_not_stored(db):
    class Failing(StubLLM):
        def draft_expectation(self, prompt, observed_response):
            raise LLMError("boom")

    cluster_logs(db, k=6)
    report = draft_cases(db, Failing(), limit=5)
    assert report.drafted == 0 and len(report.failed) == 5
    assert load_cases(db).empty


def test_export(db, tmp_path):
    cluster_logs(db, k=6)
    draft_cases(db, stub_for(db), limit=8)
    approve_all_drafts(db)
    out = tmp_path / "evalset.jsonl"
    assert export_evalset(db, out) == 8
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert set(first) == {"case_id", "cluster_label", "prompt", "expected_output", "grading_criteria"}


# --- 04 score + 05 regress ---------------------------------------------------


@pytest.fixture
def evalset(db):
    cluster_logs(db, k=6)
    draft_cases(db, stub_for(db), limit=24)
    approve_all_drafts(db)
    return db


def test_scoring_requires_approved_cases(db):
    with pytest.raises(ValueError):
        score_model(db, stub_for(db), "stub-v1")


def test_regression_is_flagged(evalset):
    llm = stub_for(evalset)
    base = score_model(evalset, llm, "stub-v1")
    cand = score_model(evalset, llm, "stub-v2")  # the stub degrades refund answers for stub-v2
    report = compare_runs(evalset, base, cand)

    assert report.has_regression
    assert len(report.regressed_cases) > 0
    assert report.regressed_cases["prompt"].str.lower().str.contains("refund").all()
    assert report.cand_pass_rate < report.base_pass_rate
    assert "REGRESSION" in report.to_markdown()


def test_identical_model_is_not_flagged(evalset):
    llm = stub_for(evalset)
    a = score_model(evalset, llm, "stub-v1")
    b = score_model(evalset, llm, "stub-v1")
    report = compare_runs(evalset, a, b)
    assert not report.has_regression and report.regressed_cases.empty


def test_errored_cases_count_against_the_candidate(evalset):
    class Flaky(StubLLM):
        def generate(self, model, prompt, system=None):
            if model == "broken":
                raise LLMError("API down")
            return super().generate(model, prompt, system)

    llm = Flaky(replay=stub_for(evalset).replay)
    base = score_model(evalset, llm, "stub-v1")
    cand = score_model(evalset, llm, "broken")
    with connect(evalset) as con:
        n_errors, pass_rate = con.execute(
            "SELECT n_errors, pass_rate FROM runs WHERE run_id = ?", [cand]
        ).fetchall()[0]
    assert n_errors == len(load_cases(evalset, "approved")) and pass_rate == 0
    assert compare_runs(evalset, base, cand).has_regression


def test_thresholds_can_tolerate_some_regressed_cases(evalset):
    llm = stub_for(evalset)
    base = score_model(evalset, llm, "stub-v1")
    cand = score_model(evalset, llm, "stub-v2")
    lenient = Thresholds(max_regressed_cases=100, cluster_drop=10, pass_rate_drop=1.0)
    assert not compare_runs(evalset, base, cand, lenient).has_regression


def test_cli_demo_flow(tmp_path, capsys):
    from evalgen.cli import main

    db = str(tmp_path / "cli.duckdb")
    logs = str(tmp_path / "logs.jsonl")
    assert main(["demo-data", "--out", logs, "-n", "200"]) == 0
    assert main(["--db", db, "ingest", logs]) == 0
    assert main(["--db", db, "cluster", "-k", "6"]) == 0
    assert main(["--db", db, "draft", "--limit", "20"]) == 0
    assert main(["--db", db, "approve", "--all"]) == 0
    assert main(["--db", db, "score", "--model", "stub-v1"]) == 0
    assert main(["--db", db, "score", "--model", "stub-v2"]) == 0
    assert main(["--db", db, "compare"]) == 1  # regression -> non-zero exit for CI
    assert "REGRESSION" in capsys.readouterr().out
