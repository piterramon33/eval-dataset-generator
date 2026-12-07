"""Step 03 - draft expected outputs with an LLM, then review them by hand.

Drafting only ever creates cases with status 'draft'. A case enters the eval set
when a person approves it (in the Streamlit app, or `evalgen approve`).
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .cluster import select_candidates
from .db import connect, scalar
from .llm import LLM, LLMError
from .models import EvalCase

STATUSES = ("draft", "approved", "rejected")


@dataclass
class DraftReport:
    drafted: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (log_id, reason)


def draft_cases(db_path: str | Path, llm: LLM, limit: int = 30, workers: int = 4) -> DraftReport:
    """Draft reference answers for the most important logs that have no eval case yet."""
    candidates = select_candidates(db_path, limit)
    report = DraftReport()
    if candidates.empty:
        return report

    def draft_one(row):
        try:
            return llm.draft_expectation(row.prompt, row.response)
        except LLMError as exc:
            return exc

    rows = list(candidates.itertuples(index=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        drafts = list(pool.map(draft_one, rows))

    records = []
    for row, draft in zip(rows, drafts):
        if isinstance(draft, LLMError):
            report.failed.append((row.log_id, str(draft)))
            continue
        records.append(
            {
                "case_id": "case_" + hashlib.sha1(row.log_id.encode()).hexdigest()[:10],
                "log_id": row.log_id,
                "cluster_label": row.cluster_label,
                "prompt": row.prompt,
                "observed_response": row.response,
                "expected_output": draft.expected_output,
                "grading_criteria": json.dumps(draft.grading_criteria),
                "draft_notes": draft.notes
                + ("" if draft.observed_response_ok else " [Logged response judged NOT acceptable.]"),
                "drafted_by": getattr(llm, "draft_model", llm.name),
            }
        )
    if records:
        cols = ", ".join(records[0])
        with connect(db_path) as con:
            con.register("_drafts", pd.DataFrame.from_records(records))
            con.execute(f"INSERT OR IGNORE INTO eval_cases ({cols}) SELECT {cols} FROM _drafts")
            con.unregister("_drafts")
    report.drafted = len(records)
    return report


def review_case(
    db_path: str | Path,
    case_id: str,
    status: str,
    expected_output: str | None = None,
    grading_criteria: list[str] | None = None,
    reviewer_notes: str | None = None,
) -> None:
    """Record a human decision on one case, optionally with edits."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    if grading_criteria is not None:
        grading_criteria = [c.strip() for c in grading_criteria if c.strip()]
        if status == "approved" and not grading_criteria:
            raise ValueError("an approved case needs at least one grading criterion")
    if status == "approved" and expected_output is not None and not expected_output.strip():
        raise ValueError("an approved case needs an expected output")
    with connect(db_path) as con:
        con.execute(
            """
            UPDATE eval_cases SET
                status = ?,
                expected_output = coalesce(?, expected_output),
                grading_criteria = coalesce(?, grading_criteria),
                reviewer_notes = coalesce(?, reviewer_notes),
                reviewed_at = CASE WHEN ? = 'draft' THEN NULL ELSE now() END
            WHERE case_id = ?
            """,
            [
                status,
                expected_output,
                None if grading_criteria is None else json.dumps(grading_criteria),
                reviewer_notes,
                status,
                case_id,
            ],
        )


def approve_all_drafts(db_path: str | Path) -> int:
    """Approve every pending draft unseen. For demos and tests only: it skips the review."""
    with connect(db_path) as con:
        n = scalar(con, "SELECT count(*) FROM eval_cases WHERE status = 'draft'")
        con.execute(
            "UPDATE eval_cases SET status = 'approved', reviewed_at = now(), "
            "reviewer_notes = 'bulk-approved without review' WHERE status = 'draft'"
        )
    return n


def load_cases(db_path: str | Path, status: str | None = None) -> pd.DataFrame:
    query = "SELECT * FROM eval_cases"
    params: list = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    with connect(db_path) as con:
        return con.execute(query + " ORDER BY cluster_label, case_id", params).df()


def export_evalset(db_path: str | Path, out_path: str | Path) -> int:
    """Write the approved cases as JSONL, one validated EvalCase per line."""
    cases = load_cases(db_path, "approved")
    with Path(out_path).open("w", encoding="utf-8") as fh:
        for row in cases.itertuples(index=False):
            case = EvalCase(
                case_id=row.case_id,
                cluster_label=row.cluster_label,
                prompt=row.prompt,
                expected_output=row.expected_output,
                grading_criteria=json.loads(row.grading_criteria),
            )
            fh.write(case.model_dump_json() + "\n")
    return len(cases)
