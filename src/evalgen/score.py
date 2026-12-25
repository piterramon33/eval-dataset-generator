"""Step 04 - score a model version against the approved eval set."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .db import connect, insert_df, scalar
from .draft import load_cases
from .llm import LLM, LLMError
from .models import PASS_SCORE


CONTEXT_SUFFIX = " + app context"


def system_fingerprint(system: str | None) -> str:
    """SHA-256 of the system prompt, or '' for none. Stored with each run so a retry can
    check it is given the same prompt the run was scored with."""
    return hashlib.sha256(system.encode("utf-8")).hexdigest() if system else ""


def _usage(llm: LLM) -> tuple[int, int] | None:
    usage = getattr(llm, "usage", None)
    return usage() if usage else None


def _spent(before, after) -> tuple[int | None, int | None]:
    if before is None or after is None:
        return None, None
    return after[0] - before[0], after[1] - before[1]


def judge_label(llm: LLM, context: str | None) -> str:
    """The judge name stored with a run. A judge that read the application context grades
    differently from one that did not, so the two get different names and their runs are
    never mixed up."""
    return llm.name + CONTEXT_SUFFIX if context else llm.name


def score_model(
    db_path: str | Path,
    llm: LLM,
    model: str,
    system: str | None = None,
    workers: int = 4,
    judge_context: bool = True,
) -> str:
    """Run `model` on every approved case, grade each output, store the run. Returns the run id.

    With `judge_context` (the default), the judge also reads `system`, so a fact the model
    was given is not graded as invented just because the reference leaves it out.

    A case whose generation or grading call fails is stored with a NULL score and
    counted as not passed, so an outage can never look like a clean run.
    """
    cases = load_cases(db_path, "approved")
    if cases.empty:
        raise ValueError("the eval set is empty: approve some cases first")
    context = system if judge_context and getattr(llm, "reads_context", False) else None

    before = _usage(llm)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pd.DataFrame(
            list(pool.map(
                lambda c: _score_case(llm, model, system, c, context=context),
                cases.itertuples(index=False),
            ))
        )
    tokens_in, tokens_out = _spent(before, _usage(llm))

    run_id = _new_run_id(model)
    results.insert(0, "run_id", run_id)
    with connect(db_path) as con:
        con.execute(
            "INSERT INTO runs (run_id, model, judge, n_cases, n_errors, system_sha256, "
            "input_tokens, output_tokens) VALUES (?, ?, ?, ?, 0, ?, ?, ?)",
            [run_id, model, judge_label(llm, context), len(results),
             system_fingerprint(system), tokens_in, tokens_out],
        )
        insert_df(con, "results", results, _RESULT_COLUMNS)
        _refresh_summary(con, run_id)
    return run_id


def retry_errors(
    db_path: str | Path,
    llm: LLM,
    run_id: str,
    system: str | None = None,
    workers: int = 4,
) -> tuple[int, int]:
    """Score again the cases of `run_id` whose model or judge call failed, in place.

    The run keeps its id, model and every case that already has a score. A case whose
    output was generated before its judge call failed is only judged again, so the
    output being graded stays the one the run produced. Pass the same system prompt
    the run was scored with; if its judge read that prompt as context, so does the retry.
    Returns (cases retried, cases still failing).
    """
    with connect(db_path) as con:
        run = con.execute(
            "SELECT model, judge, system_sha256 FROM runs WHERE run_id = ?", [run_id]
        ).fetchall()
        if not run:
            raise ValueError(f"unknown run: {run_id}")
        model, judge, run_sha = run[0]
        _check_system(run_id, run_sha, system)
        context = _run_context(llm, run_id, judge, system)
        failed = con.execute(
            "SELECT r.case_id, r.output, e.prompt, e.expected_output, e.grading_criteria "
            "FROM results r JOIN eval_cases e USING (case_id) "
            "WHERE r.run_id = ? AND r.error IS NOT NULL ORDER BY r.case_id",
            [run_id],
        ).df()
    if failed.empty:
        return 0, 0

    before = _usage(llm)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        retried = pd.DataFrame(
            list(pool.map(
                lambda c: _score_case(llm, model, system, c, output=_none(c.output), context=context),
                failed.itertuples(index=False),
            ))
        )
    tokens_in, tokens_out = _spent(before, _usage(llm))

    with connect(db_path) as con:
        # Add the retry's tokens. A run with no recorded tokens stays NULL (NULL + n is NULL),
        # so a total is never shown that covers only part of the run.
        con.execute(
            "UPDATE runs SET input_tokens = input_tokens + ?, output_tokens = output_tokens + ? "
            "WHERE run_id = ?",
            [tokens_in, tokens_out, run_id],
        )
        for r in retried.itertuples(index=False):
            score = _none(r.score)
            con.execute(
                "UPDATE results SET output = ?, score = ?, passed = ?, rationale = ?, error = ? "
                "WHERE run_id = ? AND case_id = ?",
                [_none(r.output), None if score is None else int(score), bool(r.passed),
                 _none(r.rationale), _none(r.error), run_id, r.case_id],
            )
        _refresh_summary(con, run_id)
    return len(retried), int(retried["error"].notna().sum())


def _check_system(run_id: str, run_sha: str | None, system: str | None) -> None:
    # NULL: the run predates the fingerprint, so there is nothing to check against.
    if run_sha is not None and system_fingerprint(system) != run_sha:
        if run_sha == "":
            why = "without a system prompt: do not pass one"
        elif not system:
            why = "with a system prompt: pass its system prompt (--system-file)"
        else:
            why = "with a different system prompt: pass the same --system-file as the run"
        raise ValueError(f"run {run_id} was scored {why}")


def _run_context(llm: LLM, run_id: str, judge: str, system: str | None) -> str | None:
    """The context to judge with so the run keeps one judge: its system prompt if the run's
    judge read it, else none. Refuses a different judge."""
    if judge == judge_label(llm, "context"):
        if not system:
            raise ValueError(f"run {run_id} was judged with the app context: pass its system prompt")
        return system
    if judge == llm.name:
        return None
    raise ValueError(f"run {run_id} was judged by {judge}, not {llm.name}: use the same judge")


def _new_run_id(model: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}-{stamp}-{uuid.uuid4().hex[:4]}"


# --- Scoring through the Message Batches API -----------------------------------
#
# Two batches, because the judge needs the outputs: all generations first, then all judge
# calls on the outputs that came back. Each batch id is stored as soon as the batch is
# created, so a process that stops (or is stopped) picks the batch up again with
# resume_batch instead of paying for it twice. The run reaches `runs` and `results` only
# when both batches are read, in one transaction.

_CUSTOM_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # what the Batches API accepts
POLL_DELAYS = (10, 20, 30, 60)  # seconds between status checks; the last one repeats


def score_model_batch(
    db_path: str | Path,
    llm: LLM,
    model: str,
    system: str | None = None,
    judge_context: bool = True,
    wait: bool = True,
    sleep=time.sleep,
) -> tuple[str, bool]:
    """Score `model` on every approved case through two batches at half the price.

    Returns (run id, finished). With `wait`, it polls until both batches end; without, it
    returns after the first check and resume_batch carries on later. The stored run looks
    exactly like one from score_model, so compare, retry and the app work unchanged."""
    run_id = start_batch(db_path, llm, model, system, judge_context)
    return run_id, resume_batch(db_path, llm, run_id, system, wait=wait, sleep=sleep)


def start_batch(
    db_path: str | Path,
    llm: LLM,
    model: str,
    system: str | None = None,
    judge_context: bool = True,
) -> str:
    """Submit the generation batch and record it. Returns the run id to resume."""
    cases = load_cases(db_path, "approved")
    if cases.empty:
        raise ValueError("the eval set is empty: approve some cases first")
    bad = [c for c in cases["case_id"] if not _CUSTOM_ID.match(c)]
    if bad:
        raise ValueError(f"case ids the Batches API would reject: {bad[:3]}")
    context = system if judge_context and getattr(llm, "reads_context", False) else None
    run_id = _new_run_id(model)

    batch_id = llm.submit_batch(
        [(c.case_id, llm.generate_request(model, c.prompt, system)) for c in cases.itertuples(index=False)]
    )
    with connect(db_path) as con:
        con.execute(
            "INSERT INTO batch_jobs (run_id, model, judge, system_sha256, generate_batch_id) "
            "VALUES (?, ?, ?, ?, ?)",
            [run_id, model, judge_label(llm, context), system_fingerprint(system), batch_id],
        )
    return run_id


def resume_batch(
    db_path: str | Path,
    llm: LLM,
    run_id: str,
    system: str | None = None,
    wait: bool = True,
    sleep=time.sleep,
) -> bool:
    """Carry a batch run forward from where it stopped. Returns True once it is stored.

    Pass the same system prompt the run was started with; the judge must be the same too.
    The cases come from the batch itself, not from today's eval set."""
    with connect(db_path) as con:
        job = con.execute(
            "SELECT model, judge, system_sha256, generate_batch_id, judge_batch_id "
            "FROM batch_jobs WHERE run_id = ?", [run_id]
        ).fetchall()
        if not job:
            done = scalar(con, "SELECT count(*) FROM runs WHERE run_id = ?", [run_id])
            raise ValueError(
                f"run {run_id} is already stored" if done else f"no batch run in progress: {run_id}"
            )
    model, judge, run_sha, gen_id, judge_id = job[0]
    _check_system(run_id, run_sha, system)
    context = _run_context(llm, run_id, judge, system)

    if judge_id is None:
        if not _wait_for(llm, gen_id, wait, sleep):
            return False
        judge_id = _submit_judging(db_path, llm, run_id, gen_id, context)
    verdicts = {}
    if judge_id:  # '' when no generation succeeded, so there was nothing to judge
        if not _wait_for(llm, judge_id, wait, sleep):
            return False
        verdicts = llm.batch_results(judge_id)
    _store_batch_run(db_path, llm, run_id, verdicts)
    return True


def _wait_for(llm: LLM, batch_id: str, wait: bool, sleep) -> bool:
    checks = 0
    while not llm.batch_ended(batch_id):
        if not wait:
            return False
        sleep(POLL_DELAYS[min(checks, len(POLL_DELAYS) - 1)])
        checks += 1
    return True


def _submit_judging(db_path, llm: LLM, run_id: str, gen_id: str, context: str | None) -> str:
    """Read the generation batch, keep its outputs, and submit the judge batch."""
    results = llm.batch_results(gen_id)
    rows, tokens_in, tokens_out = [], 0, 0
    for case_id, item in results.items():
        output, error = None, None
        if isinstance(item, LLMError):
            error = str(item)
        else:
            t_in, t_out = llm.message_tokens(item)
            tokens_in, tokens_out = tokens_in + t_in, tokens_out + t_out
            try:
                output = llm.output_from(item)
            except LLMError as exc:
                error = str(exc)
        rows.append((run_id, case_id, output, error))

    with connect(db_path) as con:
        cases = {
            r[0]: r[1:]
            for r in con.execute(
                "SELECT case_id, prompt, expected_output, grading_criteria FROM eval_cases"
            ).fetchall()
        }
        rows = [
            (r, c, o, e if e or c in cases else "the case was removed from the eval set")
            for r, c, o, e in rows
        ]
        requests = [
            (case_id, llm.judge_request(
                cases[case_id][0], cases[case_id][1], json.loads(cases[case_id][2]), output,
                context=context,
            ))
            for _, case_id, output, error in rows if error is None
        ]
        con.execute("BEGIN TRANSACTION")
        con.execute("DELETE FROM batch_outputs WHERE run_id = ?", [run_id])
        con.executemany("INSERT INTO batch_outputs VALUES (?, ?, ?, ?)", rows)
        con.execute(
            "UPDATE batch_jobs SET gen_input_tokens = ?, gen_output_tokens = ? WHERE run_id = ?",
            [tokens_in, tokens_out, run_id],
        )
        con.execute("COMMIT")

    judge_id = llm.submit_batch(requests) if requests else ""
    with connect(db_path) as con:
        con.execute("UPDATE batch_jobs SET judge_batch_id = ? WHERE run_id = ?", [judge_id, run_id])
    return judge_id


def _store_batch_run(db_path, llm: LLM, run_id: str, verdicts: dict) -> None:
    with connect(db_path) as con:
        model, judge, run_sha, gen_id, judge_id, gen_in, gen_out = con.execute(
            "SELECT model, judge, system_sha256, generate_batch_id, judge_batch_id, "
            "gen_input_tokens, gen_output_tokens FROM batch_jobs WHERE run_id = ?", [run_id]
        ).fetchall()[0]
        outputs = con.execute(
            "SELECT case_id, output, error FROM batch_outputs WHERE run_id = ? ORDER BY case_id",
            [run_id],
        ).fetchall()

    rows, tokens_in, tokens_out = [], gen_in or 0, gen_out or 0
    for case_id, output, error in outputs:
        row = {"run_id": run_id, "case_id": case_id, "output": output, "score": None,
               "passed": False, "rationale": None, "error": error}
        if error is None:
            item = verdicts.get(case_id, LLMError("the judge batch returned no result for this case"))
            if isinstance(item, LLMError):
                row["error"] = str(item)
            else:
                t_in, t_out = llm.message_tokens(item)
                tokens_in, tokens_out = tokens_in + t_in, tokens_out + t_out
                try:
                    verdict = llm.verdict_from(item)
                    row.update(score=verdict.score, passed=verdict.score >= PASS_SCORE,
                               rationale=verdict.rationale)
                except LLMError as exc:
                    row["error"] = str(exc)
        rows.append(row)

    results = pd.DataFrame(
        rows, columns=["run_id", "case_id", "output", "score", "passed", "rationale", "error"]
    )
    with connect(db_path) as con:
        con.execute("BEGIN TRANSACTION")
        con.execute(
            "INSERT INTO runs (run_id, model, judge, n_cases, n_errors, system_sha256, "
            "input_tokens, output_tokens, batch_ids) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)",
            [run_id, model, judge, len(results), run_sha, tokens_in, tokens_out,
             ",".join(b for b in (gen_id, judge_id) if b)],
        )
        insert_df(con, "results", results, _RESULT_COLUMNS)
        _refresh_summary(con, run_id)
        con.execute("DELETE FROM batch_outputs WHERE run_id = ?", [run_id])
        con.execute("DELETE FROM batch_jobs WHERE run_id = ?", [run_id])
        con.execute("COMMIT")


def list_batch_jobs(db_path: str | Path) -> pd.DataFrame:
    with connect(db_path) as con:
        return con.execute(
            "SELECT run_id, model, judge, generate_batch_id, judge_batch_id, created_at "
            "FROM batch_jobs ORDER BY created_at DESC"
        ).df()


_RESULT_COLUMNS = (
    "run_id, case_id, CAST(output AS VARCHAR), CAST(score AS INTEGER), passed, "
    "CAST(rationale AS VARCHAR), CAST(error AS VARCHAR)"
)


def _score_case(
    llm: LLM,
    model: str,
    system: str | None,
    case,
    output: str | None = None,
    context: str | None = None,
) -> dict:
    """Generate (unless `output` is given) and judge one case; an LLMError becomes `error`."""
    result = {"case_id": case.case_id, "output": output, "score": None,
              "passed": False, "rationale": None, "error": None}
    try:
        if output is None:
            result["output"] = llm.generate(model, case.prompt, system)
        args = (case.prompt, case.expected_output, json.loads(case.grading_criteria), result["output"])
        # Only pass context when there is some, so a judge written before it existed still works.
        verdict = llm.judge(*args, context=context) if context else llm.judge(*args)
    except LLMError as exc:
        result["error"] = str(exc)
        return result
    result.update(
        score=verdict.score, passed=verdict.score >= PASS_SCORE, rationale=verdict.rationale
    )
    return result


def _none(value):
    """pandas turns missing values into NaN; the database wants NULL."""
    return None if value is None or (isinstance(value, float) and pd.isna(value)) else value


def _refresh_summary(con, run_id: str) -> None:
    """Recompute a run's counts, mean score and pass rate from its stored results."""
    con.execute(
        """
        UPDATE runs SET
            n_cases    = s.n,
            n_errors   = s.errors,
            mean_score = s.mean_score,
            pass_rate  = s.pass_rate
        FROM (
            SELECT count(*) AS n,
                   count(error) AS errors,
                   avg(score) AS mean_score,
                   avg(CASE WHEN passed THEN 1.0 ELSE 0.0 END) AS pass_rate
            FROM results WHERE run_id = ?
        ) s
        WHERE runs.run_id = ?
        """,
        [run_id, run_id],
    )


def list_runs(db_path: str | Path) -> pd.DataFrame:
    with connect(db_path) as con:
        return con.execute("SELECT * FROM runs ORDER BY created_at DESC, run_id DESC").df()
