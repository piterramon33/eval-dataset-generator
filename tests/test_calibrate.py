"""Judge validation: blind labeling queue and human-judge agreement metrics."""

import pytest

from evalgen.calibrate import compute_agreement, label_counts, labeling_queue, save_label
from evalgen.cluster import cluster_logs
from evalgen.db import connect
from evalgen.draft import approve_all_drafts, draft_cases
from evalgen.ingest import ingest_file
from evalgen.llm import StubLLM
from evalgen.sample_data import write_sample_logs
from evalgen.score import score_model


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """A database with one run whose judge scores mix passes (5) and fails (1)."""
    tmp = tmp_path_factory.mktemp("calibrate")
    logs, db = tmp / "logs.jsonl", tmp / "base.duckdb"
    write_sample_logs(logs, n=160)
    ingest_file(logs, db)
    cluster_logs(db, k=5)
    with connect(db) as con:
        replay = dict(con.execute("SELECT prompt, response FROM logs WHERE NOT error").fetchall())
    llm = StubLLM(replay=replay)
    draft_cases(db, llm, limit=24)
    approve_all_drafts(db)
    run_id = score_model(db, llm, "stub-v2")  # stub-v2 answers refund prompts badly
    return db, run_id


@pytest.fixture
def db(scored, tmp_path):
    """A fresh copy per test, so labels never leak between tests."""
    src, run_id = scored
    copy = tmp_path / "copy.duckdb"
    copy.write_bytes(src.read_bytes())
    return copy, run_id


def judge_scores(db, run_id) -> dict[str, int]:
    with connect(db) as con:
        rows = con.execute(
            "SELECT case_id, score FROM results WHERE run_id = ? AND score IS NOT NULL", [run_id]
        ).fetchall()
    return dict(rows)


def test_fixture_has_passes_and_fails(db):
    scores = set(judge_scores(*db).values())
    assert any(s >= 4 for s in scores) and any(s < 4 for s in scores)


def test_queue_is_blind_and_mixes_score_levels(db):
    path, run_id = db
    queue = labeling_queue(path, run_id)
    assert not {"score", "rationale", "passed"} & set(queue.columns)
    scores = judge_scores(path, run_id)
    assert len(queue) == len(scores)
    # The first two items come from different judge score levels.
    first_two = [scores[c] for c in queue["case_id"].head(2)]
    assert first_two[0] != first_two[1]


def test_queue_keeps_alternating_while_labeling(db):
    """Labeling one output must not push the same score level back to the front."""
    path, run_id = db
    scores = judge_scores(path, run_id)
    original = list(labeling_queue(path, run_id)["case_id"])
    first = original[0]
    save_label(path, run_id, first, scores[first])
    after = list(labeling_queue(path, run_id)["case_id"])
    assert after == original[1:]
    assert scores[after[0]] != scores[first]


def test_labels_leave_the_queue_and_can_be_corrected(db):
    path, run_id = db
    case_id = labeling_queue(path, run_id).iloc[0].case_id
    save_label(path, run_id, case_id, 3, "ana", "first try")
    save_label(path, run_id, case_id, 4, "ana", "on reflection")
    labeled, total = label_counts(path, run_id)
    assert labeled == 1 and total == len(judge_scores(path, run_id))
    assert case_id not in set(labeling_queue(path, run_id)["case_id"])
    with connect(path) as con:
        assert con.execute("SELECT human_score FROM judge_labels").fetchall() == [(4,)]


def test_bad_labels_are_rejected(db):
    path, run_id = db
    case_id = labeling_queue(path, run_id).iloc[0].case_id
    with pytest.raises(ValueError):
        save_label(path, run_id, case_id, 6)
    with pytest.raises(ValueError):
        save_label(path, run_id, "case_does_not_exist", 3)


def test_no_labels_is_an_error(db):
    with pytest.raises(ValueError, match="no human labels"):
        compute_agreement(*db)


def test_perfect_agreement(db):
    path, run_id = db
    scores = judge_scores(path, run_id)
    for case_id, s in scores.items():
        save_label(path, run_id, case_id, s)
    report = compute_agreement(path, run_id, min_labels=len(scores))
    assert report.n == len(scores)
    assert report.exact == report.pass_agreement == report.within_one == 1.0
    assert report.pass_kappa == pytest.approx(1.0) and report.bias == 0
    assert report.false_passes == report.false_fails == 0
    assert report.disagreements.empty and report.trustworthy
    assert int(report.confusion.to_numpy().trace()) == len(scores)


def test_lenient_judge_is_caught(db):
    """The labeler fails half of what the judge passed: false passes, positive bias."""
    path, run_id = db
    scores = judge_scores(path, run_id)
    passed = sorted(c for c, s in scores.items() if s >= 4)
    flipped = set(passed[: len(passed) // 2])
    for case_id, s in scores.items():
        save_label(path, run_id, case_id, 2 if case_id in flipped else s, notes="too generous")
    report = compute_agreement(path, run_id, min_labels=1)

    assert report.false_passes == len(flipped) and report.false_fails == 0
    assert report.bias > 0
    assert set(report.disagreements["case_id"]) == flipped
    assert not report.trustworthy
    assert any("pass/fail agreement" in p for p in report.problems)
    assert "NOT VALIDATED" in report.to_markdown()


def test_one_sided_labels_cannot_validate(db):
    """Labeling only passing outputs says nothing about whether the judge catches failures."""
    path, run_id = db
    for case_id, s in judge_scores(path, run_id).items():
        if s >= 4:
            save_label(path, run_id, case_id, s)
    report = compute_agreement(path, run_id, min_labels=1)
    assert report.pass_kappa is None
    assert any("both passing and failing" in p for p in report.problems)


def test_too_few_labels(db):
    path, run_id = db
    scores = judge_scores(path, run_id)
    for case_id in labeling_queue(path, run_id)["case_id"].head(4):
        save_label(path, run_id, case_id, scores[case_id])
    report = compute_agreement(path, run_id)  # default minimum is 30
    assert any("only 4 labels" in p for p in report.problems)


def test_cli_exit_codes(db):
    from evalgen.cli import main

    path, run_id = db
    assert main(["--db", str(path), "judge-agreement"]) == 2  # no labels yet
    scores = judge_scores(path, run_id)
    for case_id, s in scores.items():
        save_label(path, run_id, case_id, s)
    args = ["--db", str(path), "judge-agreement", "--run", run_id]
    assert main(args + ["--min-labels", str(len(scores))]) == 0
    assert main(args + ["--min-labels", str(len(scores) + 1)]) == 1
