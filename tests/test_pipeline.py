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
from evalgen.score import retry_errors, score_model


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


# --- 04 scoring through batches ------------------------------------------------


class BatchStub(StubLLM):
    """The stub with in-memory batches that counts how many it was asked to create."""

    def __init__(self, replay, hold=frozenset(), fail=frozenset()):
        super().__init__(replay=replay)
        self.hold, self.fail, self.created = frozenset(hold), set(fail), 0

    def submit_batch(self, requests):
        self.created += 1
        return super().submit_batch(requests)

    def batch_results(self, batch_id):
        out = super().batch_results(batch_id)
        kind = self.batches[batch_id][0][1]["kind"]
        for case_id in self.fail:  # a request the batch could not run
            if case_id in out and kind == "generate":
                out[case_id] = LLMError("batch request failed, api_error: Internal server error")
        return out


def _table(db, run_id):
    df = _results(db, run_id)
    return df.astype(object).where(df.notna(), None).to_dict("records")


def _pending(db):
    with connect(db) as con:
        return con.execute("SELECT count(*) FROM batch_jobs").fetchall()[0][0], con.execute(
            "SELECT count(*) FROM batch_outputs").fetchall()[0][0]


def test_batch_run_stores_the_same_results_as_a_direct_run(evalset):
    from evalgen.score import score_model_batch

    llm = BatchStub(stub_for(evalset).replay)
    direct = score_model(evalset, llm, "stub-v2", system="FACTS")
    batch, finished = score_model_batch(evalset, llm, "stub-v2", system="FACTS", sleep=None)

    assert finished and llm.created == 2
    assert _table(evalset, batch) == _table(evalset, direct)
    assert _run_row(evalset, batch) == _run_row(evalset, direct)
    with connect(evalset) as con:
        judge, sha, ids = con.execute(
            "SELECT judge, system_sha256, batch_ids FROM runs WHERE run_id = ?", [batch]
        ).fetchall()[0]
    assert judge == "stub-judge" and len(sha) == 64 and ids == "stubbatch_1,stubbatch_2"
    assert _pending(evalset) == (0, 0)
    assert compare_runs(evalset, direct, batch).regressed_cases.empty


@pytest.mark.parametrize("held", ["generate", "judge"])
def test_a_stopped_batch_run_resumes_without_paying_twice(evalset, held):
    from evalgen.score import list_runs, resume_batch, score_model_batch

    llm = BatchStub(stub_for(evalset).replay, hold={held})
    run, finished = score_model_batch(evalset, llm, "stub-v1", wait=False)
    assert not finished
    assert run not in set(list_runs(evalset)["run_id"])  # compare and the app never see it
    assert llm.created == (1 if held == "generate" else 2)

    assert not resume_batch(evalset, llm, run, wait=False)  # still processing: no new batch
    llm.hold = frozenset()
    assert resume_batch(evalset, llm, run, wait=False)
    assert llm.created == 2 and _pending(evalset) == (0, 0)
    assert run in set(list_runs(evalset)["run_id"])
    with pytest.raises(ValueError, match="already stored"):
        resume_batch(evalset, llm, run)


def test_a_crash_while_storing_the_run_is_resumed_from_the_ended_batch(evalset, monkeypatch):
    import evalgen.score as score

    llm = BatchStub(stub_for(evalset).replay)
    real = score.insert_df
    calls = {"n": 0}

    def crash_once(con, table, df, select="*"):
        if table == "results" and not calls["n"]:
            calls["n"] += 1
            raise OSError("disk full")
        return real(con, table, df, select)

    monkeypatch.setattr(score, "insert_df", crash_once)
    with pytest.raises(OSError):
        score.score_model_batch(evalset, llm, "stub-v1", sleep=None)
    [run] = score.list_batch_jobs(evalset)["run_id"]
    assert run not in set(score.list_runs(evalset)["run_id"])  # the transaction rolled back

    assert score.resume_batch(evalset, llm, run)
    assert llm.created == 2 and _run_row(evalset, run)[0] == len(load_cases(evalset, "approved"))


def test_batch_failures_are_stored_as_errors_and_retry_finishes_them(evalset):
    from evalgen.score import score_model_batch

    cases = list(load_cases(evalset, "approved")["case_id"])
    llm = BatchStub(stub_for(evalset).replay, fail=set(cases[:2]))
    run, _ = score_model_batch(evalset, llm, "stub-v1", sleep=None)
    errors = {r.case_id: r.error for r in _results(evalset, run).itertuples()
              if isinstance(r.error, str)}  # a missing error comes back as NaN, which is truthy
    assert set(errors) == set(cases[:2]) and "Internal server error" in errors[cases[0]]

    assert retry_errors(evalset, stub_for(evalset), run) == (2, 0)


def test_no_judge_batch_when_every_generation_failed(evalset):
    from evalgen.score import score_model_batch

    cases = set(load_cases(evalset, "approved")["case_id"])
    llm = BatchStub(stub_for(evalset).replay, fail=cases)
    run, finished = score_model_batch(evalset, llm, "stub-v1", sleep=None)
    assert finished and llm.created == 1  # an empty batch would be rejected
    n_cases, n_errors, _, pass_rate = _run_row(evalset, run)
    assert n_errors == n_cases == len(cases) and pass_rate == 0


def test_resume_checks_the_system_prompt_and_the_run(evalset):
    from evalgen.score import resume_batch, score_model_batch

    llm = BatchStub(stub_for(evalset).replay, hold={"generate"})
    run, _ = score_model_batch(evalset, llm, "stub-v1", system="FACTS", wait=False)
    with pytest.raises(ValueError, match="different system prompt"):
        resume_batch(evalset, llm, run, system="OTHER")
    with pytest.raises(ValueError, match="no batch run in progress"):
        resume_batch(evalset, llm, "no-such-run")


def test_cli_batch_flow(tmp_path, capsys):
    from evalgen.cli import main

    db = str(tmp_path / "cli.duckdb")
    logs = str(tmp_path / "logs.jsonl")
    assert main(["demo-data", "--out", logs, "-n", "200"]) == 0
    for argv in (["ingest", logs], ["cluster", "-k", "6"], ["draft", "--limit", "20"],
                 ["approve", "--all"]):
        assert main(["--db", db, *argv]) == 0
    capsys.readouterr()
    assert main(["--db", db, "score", "--model", "stub-v1", "--batch"]) == 0
    out = capsys.readouterr().out
    assert "submitted batch run" in out and "pass rate" in out
    assert main(["--db", db, "resume-batch"]) == 0
    assert "no batch runs in progress" in capsys.readouterr().out


def test_cli_keeps_a_batch_run_when_checking_on_it_fails(tmp_path, capsys, monkeypatch):
    from evalgen.cli import main

    db = str(tmp_path / "cli.duckdb")
    logs = str(tmp_path / "logs.jsonl")
    assert main(["demo-data", "--out", logs, "-n", "200"]) == 0
    for argv in (["ingest", logs], ["cluster", "-k", "6"], ["draft", "--limit", "20"],
                 ["approve", "--all"]):
        assert main(["--db", db, *argv]) == 0
    capsys.readouterr()

    def offline(self, batch_id):
        raise LLMError(f"could not read batch {batch_id}: connection reset")

    monkeypatch.setattr(StubLLM, "batch_ended", offline)
    assert main(["--db", db, "score", "--model", "stub-v1", "--batch"]) == 2
    err = capsys.readouterr().err
    assert "connection reset" in err and "evalgen resume-batch --run stub-v1-" in err
    assert main(["--db", db, "resume-batch"]) == 0
    assert "stubbatch_1" in capsys.readouterr().out  # the run is kept, ready to resume


def test_mcnemar_p_matches_the_exact_binomial_tail():
    from evalgen.regress import mcnemar_p

    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(1, 0) == 0.5
    assert mcnemar_p(5, 0) == 1 / 32
    assert mcnemar_p(3, 3) == 42 / 64  # P(X >= 3), X ~ Binomial(6, 1/2)
    assert mcnemar_p(0, 4) == 1.0


def _flip_one_case(db, run_id):
    """Make one passing case of a run fail, as a single noisy judge verdict would."""
    with connect(db) as con:
        case = con.execute(
            "SELECT case_id FROM results WHERE run_id = ? AND passed ORDER BY case_id LIMIT 1",
            [run_id],
        ).fetchall()[0][0]
        con.execute(
            "UPDATE results SET passed = FALSE, score = 1 WHERE run_id = ? AND case_id = ?",
            [run_id, case],
        )
    return case


def test_min_significance_tolerates_a_single_flipped_case(evalset):
    llm = stub_for(evalset)
    base = score_model(evalset, llm, "stub-v1")
    cand = score_model(evalset, llm, "stub-v1")
    case = _flip_one_case(evalset, cand)

    default = compare_runs(evalset, base, cand)
    assert default.has_regression  # unchanged behavior without the option
    assert default.flips == (1, 0) and default.p_value == 0.5

    lenient = compare_runs(evalset, base, cand, Thresholds(min_significance=0.05))
    assert not lenient.has_regression
    assert list(lenient.regressed_cases["case_id"]) == [case]  # still listed for a person
    text = lenient.to_markdown()
    assert "no significant regression" in text and case in text and "McNemar p = 0.500" in text


def test_min_significance_still_fails_a_broad_regression(evalset):
    class Flaky(StubLLM):
        def generate(self, model, prompt, system=None):
            if model == "broken":
                raise LLMError("API down")
            return super().generate(model, prompt, system)

    llm = Flaky(replay=stub_for(evalset).replay)
    base = score_model(evalset, llm, "stub-v1")
    cand = score_model(evalset, llm, "broken")
    report = compare_runs(evalset, base, cand, Thresholds(min_significance=0.05))
    assert report.significant and report.has_regression
    assert "REGRESSION" in report.to_markdown()


def test_small_sets_say_how_much_one_case_moves_the_pass_rate(evalset):
    llm = stub_for(evalset)
    report = compare_runs(evalset, score_model(evalset, llm, "stub-v1"),
                          score_model(evalset, llm, "stub-v1"))
    n = len(report.cases)
    assert n < 50
    assert f"one case is {1 / n:.1%} of pass rate" in report.to_markdown()


def _run_row(db, run_id):
    with connect(db) as con:
        return con.execute(
            "SELECT n_cases, n_errors, mean_score, pass_rate FROM runs WHERE run_id = ?", [run_id]
        ).fetchall()[0]


def _results(db, run_id):
    with connect(db) as con:
        return con.execute(
            "SELECT case_id, output, score, passed, error FROM results WHERE run_id = ? ORDER BY case_id",
            [run_id],
        ).df()


def test_retry_rescores_only_failed_cases_and_matches_a_clean_run(evalset):
    class Flaky(StubLLM):
        down = True

        def generate(self, model, prompt, system=None):
            if self.down and "refund" in prompt.lower():
                raise LLMError("could not reach the Claude API")
            return super().generate(model, prompt, system)

    llm = Flaky(replay=stub_for(evalset).replay)
    run = score_model(evalset, llm, "stub-v1")
    before = _results(evalset, run)
    failed = set(before.loc[before.error.notna(), "case_id"])
    assert failed and _run_row(evalset, run)[1] == len(failed)

    llm.down = False
    assert retry_errors(evalset, llm, run) == (len(failed), 0)

    after = _results(evalset, run)
    clean = score_model(evalset, stub_for(evalset), "stub-v1")
    assert after.error.isna().all()
    ok = ~before.case_id.isin(failed)
    # cases that had a score were not touched (compare as records: NaN and None both mean NULL)
    as_records = lambda df: df.astype(object).where(df.notna(), None).to_dict("records")
    assert as_records(after[ok]) == as_records(before[ok])
    n, errors, mean, rate = _run_row(evalset, run)
    assert (n, errors) == (len(after), 0)
    assert (mean, rate) == pytest.approx(_run_row(evalset, clean)[2:])
    assert retry_errors(evalset, llm, run) == (0, 0)


def test_retry_after_a_judge_failure_keeps_the_generated_output(evalset):
    class JudgeDown(StubLLM):
        down = True
        generated = 0

        def generate(self, model, prompt, system=None):
            self.generated += 1
            return f"answer #{self.generated}: " + super().generate(model, prompt, system)

        def judge(self, prompt, expected_output, criteria, output):
            if self.down:
                raise LLMError("API error 529: overloaded")
            return super().judge(prompt, expected_output, criteria, output)

    llm = JudgeDown(replay=stub_for(evalset).replay)
    run = score_model(evalset, llm, "stub-v1")
    before = _results(evalset, run)
    assert before.error.notna().all() and before.output.notna().all()

    llm.down, calls = False, llm.generated
    retried, still = retry_errors(evalset, llm, run)
    after = _results(evalset, run)
    assert (retried, still) == (len(before), 0) and llm.generated == calls
    assert after.output.equals(before.output) and after.score.notna().all()


def test_retry_refuses_another_judge_or_an_unknown_run(evalset):
    llm = stub_for(evalset)
    run = score_model(evalset, llm, "stub-v1")
    other = StubLLM(replay=llm.replay)
    other.name = "some-other-judge"
    with pytest.raises(ValueError, match="same judge"):
        retry_errors(evalset, other, run)
    with pytest.raises(ValueError, match="unknown run"):
        retry_errors(evalset, llm, "no-such-run")


class ContextJudge(StubLLM):
    """A stub judge that reads the app context, like ClaudeLLM, and records what it got."""

    reads_context = True

    def __init__(self, replay):
        super().__init__(replay=replay)
        self.contexts = []

    def judge(self, prompt, expected_output, criteria, output, context=None):
        self.contexts.append(context)
        return super().judge(prompt, expected_output, criteria, output)


def _judge_of(db, run_id):
    with connect(db) as con:
        return con.execute("SELECT judge FROM runs WHERE run_id = ?", [run_id]).fetchone()[0]


def test_judge_reads_the_system_prompt_and_the_run_records_it(evalset):
    llm = ContextJudge(stub_for(evalset).replay)
    with_ctx = score_model(evalset, llm, "stub-v1", system="FACTS")
    assert set(llm.contexts) == {"FACTS"}
    assert _judge_of(evalset, with_ctx) == "stub-judge + app context"

    llm.contexts.clear()
    without = score_model(evalset, llm, "stub-v1", system="FACTS", judge_context=False)
    assert set(llm.contexts) == {None} and _judge_of(evalset, without) == "stub-judge"

    llm.contexts.clear()
    no_system = score_model(evalset, llm, "stub-v1")
    assert set(llm.contexts) == {None} and _judge_of(evalset, no_system) == "stub-judge"

    # a judge that ignores context is never labeled as having read it
    plain = score_model(evalset, stub_for(evalset), "stub-v1", system="FACTS")
    assert _judge_of(evalset, plain) == "stub-judge"


def test_retry_uses_the_context_the_run_was_judged_with(evalset):
    class Flaky(ContextJudge):
        down = True

        def generate(self, model, prompt, system=None):
            if self.down and "refund" in prompt.lower():
                raise LLMError("could not reach the Claude API")
            return super().generate(model, prompt, system)

    llm = Flaky(stub_for(evalset).replay)
    run = score_model(evalset, llm, "stub-v1", system="FACTS")
    llm.down = False
    with pytest.raises(ValueError, match="pass its system prompt"):
        retry_errors(evalset, llm, run)

    llm.contexts.clear()
    retried, still = retry_errors(evalset, llm, run, system="FACTS")
    assert retried > 0 and still == 0 and set(llm.contexts) == {"FACTS"}


def test_compare_warns_when_the_judges_differ(evalset):
    base = score_model(evalset, stub_for(evalset), "stub-v1")
    cand = score_model(evalset, ContextJudge(stub_for(evalset).replay), "stub-v1", system="FACTS")
    report = compare_runs(evalset, base, cand)
    assert not report.same_judge and "different judges" in report.to_markdown()
    same = compare_runs(evalset, base, score_model(evalset, stub_for(evalset), "stub-v1"))
    assert same.same_judge and "different judges" not in same.to_markdown()


class CountingStub(StubLLM):
    """A stub that bills 5 input and 2 output tokens per call, like a real client would."""

    def __init__(self, replay):
        super().__init__(replay=replay)
        self.calls = 0

    def usage(self):
        return 5 * self.calls, 2 * self.calls

    def generate(self, model, prompt, system=None):
        self.calls += 1
        return super().generate(model, prompt, system)

    def judge(self, prompt, expected_output, criteria, output, context=None):
        self.calls += 1
        return super().judge(prompt, expected_output, criteria, output)


def _run_meta(db, run_id):
    with connect(db) as con:
        return con.execute(
            "SELECT system_sha256, input_tokens, output_tokens FROM runs WHERE run_id = ?", [run_id]
        ).fetchall()[0]


def test_runs_record_the_system_prompt_fingerprint_and_tokens(evalset):
    from evalgen.score import system_fingerprint

    llm = CountingStub(stub_for(evalset).replay)
    n = len(load_cases(evalset, "approved"))
    run = score_model(evalset, llm, "stub-v1", system="FACTS")
    assert _run_meta(evalset, run) == (system_fingerprint("FACTS"), 5 * 2 * n, 2 * 2 * n)
    assert len(system_fingerprint("FACTS")) == 64 and system_fingerprint(None) == ""

    plain = score_model(evalset, stub_for(evalset), "stub-v1")
    assert _run_meta(evalset, plain) == ("", 0, 0)


def test_retry_checks_the_system_prompt_and_adds_its_tokens(evalset):
    class Flaky(CountingStub):
        down = True

        def generate(self, model, prompt, system=None):
            if self.down and "refund" in prompt.lower():
                raise LLMError("could not reach the Claude API")
            return super().generate(model, prompt, system)

    llm = Flaky(stub_for(evalset).replay)
    run = score_model(evalset, llm, "stub-v1", system="FACTS")
    _, tin, tout = _run_meta(evalset, run)
    llm.down = False

    with pytest.raises(ValueError, match="different system prompt"):
        retry_errors(evalset, llm, run, system="OTHER FACTS")
    with pytest.raises(ValueError, match="pass its system prompt"):
        retry_errors(evalset, llm, run)

    before = llm.calls
    retried, still = retry_errors(evalset, llm, run, system="FACTS")
    spent = llm.calls - before
    assert retried > 0 and still == 0 and spent == 2 * retried
    assert _run_meta(evalset, run)[1:] == (tin + 5 * spent, tout + 2 * spent)

    no_system = score_model(evalset, Flaky(stub_for(evalset).replay), "stub-v1")
    with pytest.raises(ValueError, match="without a system prompt"):
        retry_errors(evalset, llm, no_system, system="FACTS")


def test_runs_from_before_the_fingerprint_are_not_blocked(evalset):
    class Flaky(StubLLM):
        down = True

        def generate(self, model, prompt, system=None):
            if self.down and "refund" in prompt.lower():
                raise LLMError("could not reach the Claude API")
            return super().generate(model, prompt, system)

    llm = Flaky(replay=stub_for(evalset).replay)
    run = score_model(evalset, llm, "stub-v1", system="FACTS")
    with connect(evalset) as con:  # what a run scored before this column existed looks like
        con.execute(
            "UPDATE runs SET system_sha256 = NULL, input_tokens = NULL, output_tokens = NULL "
            "WHERE run_id = ?", [run],
        )
    llm.down = False
    assert retry_errors(evalset, llm, run, system="ANY")[1] == 0
    assert _run_meta(evalset, run) == (None, None, None)  # no partial token total


def test_init_db_upgrades_an_old_runs_table(tmp_path):
    import duckdb

    from evalgen.db import init_db

    path = tmp_path / "old.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE runs (run_id VARCHAR PRIMARY KEY, model VARCHAR NOT NULL, "
        "judge VARCHAR NOT NULL, created_at TIMESTAMP NOT NULL DEFAULT now(), "
        "n_cases INTEGER NOT NULL, n_errors INTEGER NOT NULL, mean_score DOUBLE, pass_rate DOUBLE)"
    )
    con.execute("INSERT INTO runs (run_id, model, judge, n_cases, n_errors) VALUES ('r', 'm', 'j', 1, 0)")
    con.close()

    init_db(path)
    init_db(path)  # running it again is harmless
    with connect(path) as con:
        cols = {r[0] for r in con.execute("DESCRIBE runs").fetchall()}
        row = con.execute("SELECT system_sha256, input_tokens, output_tokens FROM runs").fetchall()
    assert {"system_sha256", "input_tokens", "output_tokens"} <= cols
    assert row == [(None, None, None)]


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
    with connect(db) as con:
        run = con.execute("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1").fetchone()[0]
    assert main(["--db", db, "retry", "--run", run]) == 0
    assert "no failed cases" in capsys.readouterr().out


# --- importing an exported eval set (the CI flow) -----------------------------


def test_import_evalset_round_trips_an_export(evalset, tmp_path):
    from evalgen.draft import import_evalset

    out = tmp_path / "evalset.jsonl"
    n = export_evalset(evalset, out)
    fresh = tmp_path / "fresh.duckdb"
    report = import_evalset(fresh, out)
    assert (report.imported, report.skipped) == (n, 0)
    cols = ["case_id", "cluster_label", "prompt", "expected_output", "grading_criteria"]
    before = load_cases(evalset, "approved")[cols].reset_index(drop=True)
    after = load_cases(fresh, "approved")[cols].reset_index(drop=True)
    assert after.equals(before)
    again = import_evalset(fresh, out)
    assert (again.imported, again.skipped) == (0, n)


def test_import_evalset_never_overwrites_a_review(evalset, tmp_path):
    from evalgen.draft import import_evalset

    out = tmp_path / "evalset.jsonl"
    export_evalset(evalset, out)
    case_id = json.loads(out.read_text(encoding="utf-8").splitlines()[0])["case_id"]
    review_case(evalset, case_id, "rejected", reviewer_notes="bad reference")
    report = import_evalset(evalset, out)
    assert report.imported == 0
    status = load_cases(evalset).set_index("case_id").loc[case_id, "status"]
    assert status == "rejected"


def test_import_evalset_rejects_a_bad_line_without_writing(tmp_path):
    from evalgen.draft import import_evalset

    good = {"case_id": "c1", "cluster_label": "t", "prompt": "p",
            "expected_output": "e", "grading_criteria": ["ok"]}
    bad = dict(good, case_id="c2", grading_criteria=[" "])
    path = tmp_path / "set.jsonl"
    path.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    fresh = tmp_path / "fresh.duckdb"
    with pytest.raises(ValueError, match="line 2"):
        import_evalset(fresh, path)
    path.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than once"):
        import_evalset(fresh, path)
    assert not fresh.exists() or load_cases(fresh).empty


def test_cli_ci_flow_scores_both_versions_in_a_fresh_db(evalset, tmp_path, capsys):
    """The steps of examples/github-actions/regression-gate.yml, with the stub LLM."""
    from evalgen.cli import main

    out = str(tmp_path / "evalset.jsonl")
    export_evalset(evalset, out)
    base_prompt = tmp_path / "base.txt"
    base_prompt.write_text("You are a support assistant.", encoding="utf-8")
    for candidate, expected in (("stub-v1", 0), ("stub-v2", 1)):
        db = str(tmp_path / f"ci-{candidate}.duckdb")
        assert main(["--db", db, "import-evalset", out]) == 0
        # Only the stub needs the logs: it answers by replaying them. Claude does not.
        assert main(["--db", db, "ingest", str(tmp_path / "logs.jsonl")]) == 0
        assert main(["--db", db, "score", "--model", "stub-v1",
                     "--system-file", str(base_prompt)]) == 0
        assert main(["--db", db, "score", "--model", candidate,
                     "--system-file", str(base_prompt)]) == 0
        report = tmp_path / f"report-{candidate}.md"
        assert main(["--db", db, "compare", "--report", str(report)]) == expected
        assert report.read_text(encoding="utf-8").startswith("# Regression report")
    capsys.readouterr()
