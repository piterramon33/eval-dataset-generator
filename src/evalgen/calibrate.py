"""Validate the LLM judge against human scores.

A person scores a sample of a run's outputs on the same 1-5 rubric the judge
uses, without seeing the judge's score. Comparing the two says whether the
judge can be trusted to gate releases, and in which direction it errs.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .db import connect
from .models import PASS_SCORE

MIN_LABELS = 30
MIN_PASS_AGREEMENT = 0.85
MIN_KAPPA = 0.6


def labeling_queue(db_path: str | Path, run_id: str) -> pd.DataFrame:
    """Unlabeled, successfully scored outputs of a run, in labeling order.

    The order interleaves the judge's score levels so that any prefix of the
    queue covers passes and fails alike. The judge's score and rationale are
    deliberately left out of the result: the labeler must not see them.
    """
    with connect(db_path) as con:
        return con.execute(
            """
            WITH ordered AS (
                -- Positions are fixed over the whole run, labeled or not, so labeling
                -- one output never reshuffles the order of the rest.
                SELECT r.case_id, r.output, r.score,
                       row_number() OVER (PARTITION BY r.score ORDER BY md5(r.case_id)) AS pos
                FROM results r
                WHERE r.run_id = ? AND r.score IS NOT NULL
            )
            SELECT o.case_id, c.cluster_label, c.prompt, c.expected_output,
                   c.grading_criteria, o.output
            FROM ordered o
            JOIN eval_cases c USING (case_id)
            WHERE o.case_id NOT IN (SELECT case_id FROM judge_labels WHERE run_id = ?)
            ORDER BY o.pos, o.score
            """,
            [run_id, run_id],
        ).df()


def save_label(
    db_path: str | Path,
    run_id: str,
    case_id: str,
    human_score: int,
    labeler: str = "",
    notes: str = "",
) -> None:
    if human_score not in range(1, 6):
        raise ValueError("human_score must be an integer from 1 to 5")
    with connect(db_path) as con:
        scored = con.execute(
            "SELECT count(*) FROM results WHERE run_id = ? AND case_id = ? AND score IS NOT NULL",
            [run_id, case_id],
        ).fetchall()[0][0]
        if not scored:
            raise ValueError(f"no scored result for case {case_id} in run {run_id}")
        con.execute(
            "INSERT OR REPLACE INTO judge_labels (run_id, case_id, human_score, labeler, notes) "
            "VALUES (?, ?, ?, ?, ?)",
            [run_id, case_id, human_score, labeler, notes],
        )


SHEET_COLUMNS = [
    "run_id", "case_id", "topic", "prompt", "reference_answer",
    "grading_criteria", "output_to_score", "your_score", "notes",
]


def export_label_sheet(db_path: str | Path, out: str | Path, run_ids: list[str]) -> int:
    """Write the unlabeled outputs of the given runs to a blind CSV for offline labeling.

    Rows alternate between runs and keep each run's queue order, so labeling any
    top part of the sheet covers every run and both passes and fails. The file
    uses ';' and a UTF-8 BOM so spreadsheet apps in comma-decimal locales open it
    in columns. Returns the number of rows written.
    """
    queues = []
    for run_id in run_ids:
        q = labeling_queue(db_path, run_id)
        q.insert(0, "run_id", run_id)
        q["_pos"] = range(len(q))
        queues.append(q)
    sheet = pd.concat(queues, ignore_index=True) if queues else pd.DataFrame()
    if sheet.empty:
        raise ValueError("nothing to label: every scored output of these runs is already labeled")
    sheet["_run"] = sheet["run_id"].map({r: i for i, r in enumerate(run_ids)})
    sheet = sheet.sort_values(["_pos", "_run"])
    sheet = pd.DataFrame({
        "run_id": sheet["run_id"],
        "case_id": sheet["case_id"],
        "topic": sheet["cluster_label"],
        "prompt": sheet["prompt"],
        "reference_answer": sheet["expected_output"],
        "grading_criteria": sheet["grading_criteria"].map(lambda s: "\n".join(json.loads(s))),
        "output_to_score": sheet["output"],
        "your_score": "",
        "notes": "",
    })
    sheet.to_csv(out, sep=";", index=False, encoding="utf-8-sig")
    return len(sheet)


def _read_sheet(path: str | Path) -> pd.DataFrame:
    raw = Path(path).read_bytes()
    # Excel saves "CSV UTF-8" with a BOM, and plain "CSV" in the Windows code page.
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    header = text.splitlines()[0] if text else ""
    sep = ";" if header.count(";") >= header.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)


def import_label_sheet(db_path: str | Path, path: str | Path, labeler: str = "") -> int:
    """Save the scores filled in a sheet from export_label_sheet; blank scores are skipped.

    Every row is checked before anything is saved, so a typo never leaves half a
    sheet imported. Returns the number of labels saved.
    """
    sheet = _read_sheet(path)
    missing = {"run_id", "case_id", "your_score"} - set(sheet.columns)
    if missing:
        raise ValueError(f"the sheet is missing columns: {', '.join(sorted(missing))}")
    if "notes" not in sheet.columns:
        sheet["notes"] = ""
    labels, bad = [], []
    for i, row in sheet.iterrows():
        cell = row["your_score"].strip().replace(",", ".")
        if not cell:
            continue
        try:
            score = float(cell)
        except ValueError:
            score = None
        if score is None or score != int(score) or int(score) not in range(1, 6):
            bad.append(f"row {i + 2}: '{row['your_score']}'")
            continue
        labels.append((row["run_id"].strip(), row["case_id"].strip(), int(score), row["notes"].strip()))
    if bad:
        raise ValueError("scores must be whole numbers from 1 to 5; fix " + "; ".join(bad))
    if not labels:
        raise ValueError("no scores filled in: write a 1-5 score in the your_score column")
    with connect(db_path) as con:
        scored = set(con.execute(
            "SELECT run_id, case_id FROM results WHERE score IS NOT NULL"
        ).fetchall())
    unknown = [f"{r} / {c}" for r, c, _, _ in labels if (r, c) not in scored]
    if unknown:
        raise ValueError("these rows match no scored output: " + "; ".join(unknown[:5]))
    for run_id, case_id, score, notes in labels:
        save_label(db_path, run_id, case_id, score, labeler, notes)
    return len(labels)


def label_counts(db_path: str | Path, run_id: str) -> tuple[int, int]:
    """(labeled, labelable) outputs for a run."""
    with connect(db_path) as con:
        return con.execute(
            """
            SELECT count(l.case_id), count(*)
            FROM results r
            LEFT JOIN judge_labels l ON l.run_id = r.run_id AND l.case_id = r.case_id
            WHERE r.run_id = ? AND r.score IS NOT NULL
            """,
            [run_id],
        ).fetchall()[0]


def _none_if_nan(x: float) -> float | None:
    return None if x is None or math.isnan(x) else float(x)


@dataclass
class AgreementReport:
    n: int
    judges: list[str]
    exact: float
    within_one: float
    pass_agreement: float
    pass_kappa: float | None      # Cohen's kappa on pass/fail
    weighted_kappa: float | None  # quadratic-weighted kappa on the 1-5 scores
    spearman: float | None
    bias: float                   # mean(judge - human): > 0 means the judge is lenient
    false_passes: int             # judge passed, human failed: the costly direction
    false_fails: int              # judge failed, human passed
    confusion: pd.DataFrame       # rows: human score, columns: judge score
    disagreements: pd.DataFrame
    min_labels: int = MIN_LABELS
    min_pass_agreement: float = MIN_PASS_AGREEMENT
    min_kappa: float = MIN_KAPPA
    problems: list[str] = field(default_factory=list)

    @property
    def trustworthy(self) -> bool:
        return not self.problems

    def to_markdown(self) -> str:
        def fmt(x, pct=False):
            if x is None:
                return "n/a"
            return f"{x:.1%}" if pct else f"{x:.2f}"

        verdict = "OK - the judge agrees with human scores" if self.trustworthy else "NOT VALIDATED"
        lines = [
            f"# Judge validation: {verdict}",
            "",
            f"{self.n} human-labeled outputs, judge {', '.join(f'`{j}`' for j in self.judges)}.",
            "",
            "| metric | value | target |",
            "|---|---|---|",
            f"| pass/fail agreement | {fmt(self.pass_agreement, True)} | >= {self.min_pass_agreement:.0%} |",
            f"| Cohen's kappa (pass/fail) | {fmt(self.pass_kappa)} | >= {self.min_kappa:.2f} |",
            f"| exact score match | {fmt(self.exact, True)} | |",
            f"| within one point | {fmt(self.within_one, True)} | |",
            f"| weighted kappa (1-5) | {fmt(self.weighted_kappa)} | |",
            f"| Spearman correlation | {fmt(self.spearman)} | |",
            f"| bias (judge - human) | {self.bias:+.2f} | near 0 |",
            f"| false passes / false fails | {self.false_passes} / {self.false_fails} | |",
            "",
        ]
        if self.problems:
            lines += ["## Problems", ""] + [f"- {p}" for p in self.problems] + [""]
        lines += [
            "## Confusion (rows: human, columns: judge)",
            "",
            "| human \\ judge | " + " | ".join(str(c) for c in self.confusion.columns) + " |",
            "|---" * (len(self.confusion.columns) + 1) + "|",
        ]
        for h, row in self.confusion.iterrows():
            lines.append(f"| {h} | " + " | ".join(str(v) for v in row) + " |")
        lines += ["", f"## Disagreements ({len(self.disagreements)})", ""]
        for d in self.disagreements.itertuples():
            lines += [
                f"- **{d.case_id}** ({d.cluster_label}): human {d.human_score}, judge {d.judge_score}",
                f"  - prompt: {d.prompt[:160]}",
                f"  - judge said: {(d.rationale or '')[:240]}",
            ]
            if d.notes:
                lines.append(f"  - labeler said: {d.notes[:240]}")
        return "\n".join(lines) + "\n"


def compute_agreement(
    db_path: str | Path,
    run_id: str | None = None,
    min_labels: int = MIN_LABELS,
    min_pass_agreement: float = MIN_PASS_AGREEMENT,
    min_kappa: float = MIN_KAPPA,
) -> AgreementReport:
    """Compare human labels with the judge's scores, for one run or all labeled runs."""
    query = """
        SELECT l.run_id, l.case_id, c.cluster_label, c.prompt, r.output,
               l.human_score, r.score AS judge_score, r.rationale, l.notes, ru.judge
        FROM judge_labels l
        JOIN results r ON r.run_id = l.run_id AND r.case_id = l.case_id
        JOIN eval_cases c ON c.case_id = l.case_id
        JOIN runs ru ON ru.run_id = l.run_id
        WHERE r.score IS NOT NULL
    """
    params: list = []
    if run_id:
        query += " AND l.run_id = ?"
        params.append(run_id)
    with connect(db_path) as con:
        df = con.execute(query + " ORDER BY l.run_id, l.case_id", params).df()
    if df.empty:
        raise ValueError("no human labels yet: label some outputs in the app's Judge check tab")

    h = df["human_score"].astype(int)
    j = df["judge_score"].astype(int)
    h_pass, j_pass = h >= PASS_SCORE, j >= PASS_SCORE
    both_classes = h_pass.nunique() == 2 and j_pass.nunique() == 2

    pass_kappa = _none_if_nan(cohen_kappa_score(h_pass, j_pass)) if both_classes else None
    weighted = (
        _none_if_nan(cohen_kappa_score(h, j, weights="quadratic", labels=[1, 2, 3, 4, 5]))
        if h.nunique() > 1 or j.nunique() > 1
        else None
    )
    spearman = _none_if_nan(h.corr(j, method="spearman")) if h.nunique() > 1 and j.nunique() > 1 else None
    pass_agreement = float((h_pass == j_pass).mean())

    confusion = pd.crosstab(h, j).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    confusion.index.name, confusion.columns.name = "human", "judge"

    df["diff"] = j - h
    disagreements = (
        df[(df["diff"].abs() >= 2) | (h_pass != j_pass)]
        .assign(_abs=lambda x: x["diff"].abs())
        .sort_values(["_abs", "case_id"], ascending=[False, True])
        .drop(columns="_abs")
        .reset_index(drop=True)
    )

    problems = []
    if len(df) < min_labels:
        problems.append(
            f"only {len(df)} label{'s' if len(df) != 1 else ''}; "
            f"label at least {min_labels} before trusting the result"
        )
    if not both_classes:
        problems.append("the labels need both passing and failing outputs, from the labeler and the judge")
    if pass_agreement < min_pass_agreement:
        problems.append(
            f"pass/fail agreement {pass_agreement:.1%} is below {min_pass_agreement:.0%}"
        )
    if pass_kappa is not None and pass_kappa < min_kappa:
        problems.append(f"Cohen's kappa {pass_kappa:.2f} is below {min_kappa:.2f}")

    return AgreementReport(
        n=len(df),
        judges=sorted(df["judge"].unique()),
        exact=float((h == j).mean()),
        within_one=float(((j - h).abs() <= 1).mean()),
        pass_agreement=pass_agreement,
        pass_kappa=pass_kappa,
        weighted_kappa=weighted,
        spearman=spearman,
        bias=float((j - h).mean()),
        false_passes=int((j_pass & ~h_pass).sum()),
        false_fails=int((~j_pass & h_pass).sum()),
        confusion=confusion,
        disagreements=disagreements,
        min_labels=min_labels,
        min_pass_agreement=min_pass_agreement,
        min_kappa=min_kappa,
        problems=problems,
    )
