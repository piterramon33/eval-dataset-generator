"""DuckDB storage. One file holds logs, clusters, the eval set and all run results."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import duckdb

SCHEMA = """
CREATE TABLE IF NOT EXISTS logs (
    log_id      VARCHAR PRIMARY KEY,
    ts          TIMESTAMP,
    prompt      VARCHAR NOT NULL,
    response    VARCHAR NOT NULL,
    model       VARCHAR,
    latency_ms  DOUBLE,
    feedback    INTEGER,
    error       BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id        INTEGER PRIMARY KEY,
    label             VARCHAR NOT NULL,
    size              INTEGER NOT NULL,
    neg_feedback_rate DOUBLE NOT NULL,
    error_rate        DOUBLE NOT NULL,
    importance        DOUBLE NOT NULL
);
CREATE TABLE IF NOT EXISTS log_clusters (
    log_id     VARCHAR PRIMARY KEY,
    cluster_id INTEGER NOT NULL,
    distance   DOUBLE NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_cases (
    case_id           VARCHAR PRIMARY KEY,
    log_id            VARCHAR NOT NULL,
    cluster_label     VARCHAR NOT NULL,
    prompt            VARCHAR NOT NULL,
    observed_response VARCHAR NOT NULL,
    expected_output   VARCHAR NOT NULL,
    grading_criteria  VARCHAR NOT NULL,   -- JSON list of strings
    draft_notes       VARCHAR NOT NULL DEFAULT '',
    drafted_by        VARCHAR NOT NULL,
    status            VARCHAR NOT NULL DEFAULT 'draft',  -- draft | approved | rejected
    reviewer_notes    VARCHAR NOT NULL DEFAULT '',
    created_at        TIMESTAMP NOT NULL DEFAULT now(),
    reviewed_at       TIMESTAMP
);
CREATE TABLE IF NOT EXISTS runs (
    run_id      VARCHAR PRIMARY KEY,
    model       VARCHAR NOT NULL,
    judge       VARCHAR NOT NULL,
    created_at  TIMESTAMP NOT NULL DEFAULT now(),
    n_cases     INTEGER NOT NULL,
    n_errors    INTEGER NOT NULL,
    mean_score  DOUBLE,
    pass_rate   DOUBLE
);
CREATE TABLE IF NOT EXISTS results (
    run_id    VARCHAR NOT NULL,
    case_id   VARCHAR NOT NULL,
    output    VARCHAR,
    score     INTEGER,            -- 1-5 from the judge; NULL if the case errored
    passed    BOOLEAN NOT NULL,
    rationale VARCHAR,
    error     VARCHAR,
    PRIMARY KEY (run_id, case_id)
);
CREATE TABLE IF NOT EXISTS judge_labels (
    run_id      VARCHAR NOT NULL,
    case_id     VARCHAR NOT NULL,
    human_score INTEGER NOT NULL,  -- 1-5, given without seeing the judge's score
    labeler     VARCHAR NOT NULL DEFAULT '',
    notes       VARCHAR NOT NULL DEFAULT '',
    labeled_at  TIMESTAMP NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, case_id)
);
-- Added after the first release; ADD COLUMN IF NOT EXISTS upgrades older databases in place.
-- system_sha256: SHA-256 of the system prompt, '' for a run without one, NULL for runs
-- created before this column existed (unknown). Tokens are model and judge together;
-- input counts cache reads and writes too. NULL means not recorded.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS system_sha256 VARCHAR;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS input_tokens BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS output_tokens BIGINT;
-- Batch runs: the generation and judge batch ids, NULL for a run scored call by call.
-- Batch tokens are billed at half the list price.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS batch_ids VARCHAR;
-- A batch run still in flight. It moves to runs and results only once both batches are
-- read, so compare, the app and `evalgen runs` never see a half-scored run.
CREATE TABLE IF NOT EXISTS batch_jobs (
    run_id            VARCHAR PRIMARY KEY,
    model             VARCHAR NOT NULL,
    judge             VARCHAR NOT NULL,
    system_sha256     VARCHAR NOT NULL,
    generate_batch_id VARCHAR,
    judge_batch_id    VARCHAR,
    gen_input_tokens  BIGINT,
    gen_output_tokens BIGINT,
    created_at        TIMESTAMP NOT NULL DEFAULT now()
);
-- The generation results of a batch run, kept while its judge batch runs.
CREATE TABLE IF NOT EXISTS batch_outputs (
    run_id  VARCHAR NOT NULL,
    case_id VARCHAR NOT NULL,
    output  VARCHAR,
    error   VARCHAR,
    PRIMARY KEY (run_id, case_id)
);
"""


def default_db_path() -> Path:
    return Path(os.environ.get("EVALGEN_DB", "evalgen.duckdb"))


@contextmanager
def connect(path: str | Path):
    """Open a short-lived connection.

    DuckDB allows a single writing process per file, so the CLI and the
    Streamlit app both open a connection per operation and close it right away
    instead of holding one open.
    """
    con = duckdb.connect(str(path))
    try:
        yield con
    finally:
        con.close()


def init_db(path: str | Path) -> None:
    with connect(path) as con:
        con.execute(SCHEMA)


def scalar(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None):
    """Return the single value of a one-row query.

    Uses fetchall() because DuckDB 2 refuses further work on a connection while a
    result is only partly fetched, which is what fetchone() leaves behind.
    """
    return con.execute(sql, params or []).fetchall()[0][0]


def insert_df(con: duckdb.DuckDBPyConnection, table: str, df, select: str = "*") -> None:
    """Append a DataFrame to a table through a temporary registered view."""
    con.register("_evalgen_tmp", df)
    try:
        con.execute(f"INSERT OR IGNORE INTO {table} SELECT {select} FROM _evalgen_tmp")
    finally:
        con.unregister("_evalgen_tmp")
