"""Step 04 - score a model version against the approved eval set."""

from __future__ import annotations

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


def score_model(
    db_path: str | Path,
    llm: LLM,
    model: str,
    system: str | None = None,
    workers: int = 4,
) -> str:
    """Run `model` on every approved case, grade each output, store the run. Returns the run id.

    A case whose generation or grading call fails is stored with a NULL score and
    counted as not passed, so an outage can never look like a clean run.
    """
    cases = load_cases(db_path, "approved")
    if cases.empty:
        raise ValueError("the eval set is empty: approve some cases first")

    def run_one(case) -> dict:
        result = {"case_id": case.case_id, "output": None, "score": None,
                  "passed": False, "rationale": None, "error": None}
        try:
            result["output"] = llm.generate(model, case.prompt, system)
            verdict = llm.judge(
                case.prompt,
                case.expected_output,
                json.loads(case.grading_criteria),
                result["output"],
            )
        except LLMError as exc:
            result["error"] = str(exc)
            return result
        result.update(
            score=verdict.score, passed=verdict.score >= PASS_SCORE, rationale=verdict.rationale
        )
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pd.DataFrame(list(pool.map(run_one, cases.itertuples(index=False))))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}-{stamp}-{uuid.uuid4().hex[:4]}"
    results.insert(0, "run_id", run_id)
    scored = results["score"].dropna()
    with connect(db_path) as con:
        con.execute(
            "INSERT INTO runs (run_id, model, judge, n_cases, n_errors, mean_score, pass_rate) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                model,
                llm.name,
                len(results),
                int(results["error"].notna().sum()),
                float(scored.mean()) if len(scored) else None,
                float(results["passed"].mean()),
            ],
        )
        insert_df(
            con,
            "results",
            results,
            "run_id, case_id, CAST(output AS VARCHAR), CAST(score AS INTEGER), passed, "
            "CAST(rationale AS VARCHAR), CAST(error AS VARCHAR)",
        )
    return run_id


def list_runs(db_path: str | Path) -> pd.DataFrame:
    with connect(db_path) as con:
        return con.execute("SELECT * FROM runs ORDER BY created_at DESC, run_id DESC").df()
