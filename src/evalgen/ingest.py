"""Step 01 - pull prompts and responses from production logs into DuckDB."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from .db import connect, init_db, insert_df, scalar
from .models import LogRecord

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_LONG_NUMBER = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")  # phones, cards, account numbers


def redact(text: str) -> str:
    """Mask the most common PII patterns. A first line of defence, not a guarantee."""
    text = _EMAIL.sub("[EMAIL]", text)
    return _LONG_NUMBER.sub("[NUMBER]", text)


@dataclass
class IngestReport:
    read: int = 0
    valid: int = 0
    inserted: int = 0
    invalid: list[tuple[int, str]] = field(default_factory=list)  # (row number, reason)

    @property
    def duplicates(self) -> int:
        return self.valid - self.inserted


def _read_rows(path: Path) -> list[tuple[int, dict | None, str]]:
    """Return (row number, raw record or None, parse error) for each row of a JSONL or CSV file."""
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        with path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    rows.append((n, None, f"invalid JSON: {exc.msg}"))
                    continue
                if isinstance(obj, dict):
                    rows.append((n, obj, ""))
                else:
                    rows.append((n, None, "row is not a JSON object"))
        return rows
    if suffix == ".csv":
        df = pd.read_csv(path, dtype=object, keep_default_na=False)
        return [
            (n, {k: (v if v != "" else None) for k, v in rec.items()}, "")
            for n, rec in enumerate(df.to_dict("records"), start=2)  # row 1 is the header
        ]
    raise ValueError(f"unsupported log format {suffix!r}; use .jsonl, .ndjson or .csv")


def _fallback_id(rec: LogRecord) -> str:
    key = f"{rec.ts}|{rec.prompt}|{rec.response}".encode()
    return hashlib.sha1(key).hexdigest()[:16]


def ingest_file(path: str | Path, db_path: str | Path, redact_pii: bool = True) -> IngestReport:
    """Validate every row with Pydantic and load the good ones. Re-ingesting is idempotent."""
    path = Path(path)
    report = IngestReport()
    records: list[dict] = []
    for n, raw, parse_error in _read_rows(path):
        report.read += 1
        if raw is None:
            report.invalid.append((n, parse_error))
            continue
        try:
            rec = LogRecord.model_validate(raw)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "row"
            report.invalid.append((n, f"{where}: {first['msg']}"))
            continue
        if redact_pii:
            rec.prompt, rec.response = redact(rec.prompt), redact(rec.response)
        if rec.log_id is None:
            rec.log_id = _fallback_id(rec)
        records.append(rec.model_dump())
    report.valid = len(records)

    init_db(db_path)
    if not records:
        return report
    df = pd.DataFrame.from_records(records).drop_duplicates("log_id")
    df["ts"] = pd.to_datetime(df["ts"])
    with connect(db_path) as con:
        before = scalar(con, "SELECT count(*) FROM logs")
        insert_df(
            con,
            "logs",
            df,
            "log_id, CAST(ts AS TIMESTAMP), prompt, response, CAST(model AS VARCHAR), "
            "CAST(latency_ms AS DOUBLE), CAST(feedback AS INTEGER), error",
        )
        report.inserted = scalar(con, "SELECT count(*) FROM logs") - before
    return report
