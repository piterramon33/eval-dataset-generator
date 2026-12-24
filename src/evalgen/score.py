"""Step 04 - score a model version against the approved eval set."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .db import connect, insert_df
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

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}-{stamp}-{uuid.uuid4().hex[:4]}"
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
        # NULL: the run predates the fingerprint, so there is nothing to check against.
        if run_sha is not None and system_fingerprint(system) != run_sha:
            if run_sha == "":
                why = "without a system prompt: do not pass one"
            elif not system:
                why = "with a system prompt: pass its system prompt (--system-file)"
            else:
                why = "with a different system prompt: pass the same --system-file as the run"
            raise ValueError(f"run {run_id} was scored {why}")
        if judge == judge_label(llm, "context"):
            if not system:
                raise ValueError(
                    f"run {run_id} was judged with the app context: pass its system prompt"
                )
            context = system
        elif judge == llm.name:
            context = None
        else:
            raise ValueError(f"run {run_id} was judged by {judge}, not {llm.name}: use the same judge")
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
