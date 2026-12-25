"""Step 05 - compare a candidate run with a baseline run and flag regressions."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from pathlib import Path

import pandas as pd

from .db import connect


@dataclass
class Thresholds:
    case_drop: int = 2            # a case regresses if its 1-5 score falls by this much...
    cluster_drop: float = 0.5     # a cluster regresses if its mean score falls by this much
    pass_rate_drop: float = 0.05  # the run regresses if its pass rate falls by more than this
    max_regressed_cases: int = 0  # how many regressed cases the gate tolerates
    # When set (for example 0.05), the gate fails only on a pass-rate drop that is beyond
    # pass_rate_drop AND significant at this level; regressed cases and clusters are still
    # listed for a person to read, but do not fail the gate on their own. None: the rules above.
    min_significance: float | None = None


SMALL_SET = 50  # below this many cases, the report says how much one case moves the pass rate


def mcnemar_p(worse: int, better: int) -> float:
    """One-sided exact McNemar test: the chance of at least `worse` pass->fail flips out of
    all flips if neither run were better, i.e. P(X >= worse) for X ~ Binomial(flips, 1/2).
    Only cases that flipped carry information, since both runs score the same cases."""
    n = worse + better
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(worse, n + 1)) / 2**n


@dataclass
class RegressionReport:
    baseline: str
    candidate: str
    cases: pd.DataFrame     # every shared case, with a `regressed` flag
    clusters: pd.DataFrame  # per-cluster means, with a `regressed` flag
    base_pass_rate: float
    cand_pass_rate: float
    base_mean: float
    cand_mean: float
    thresholds: Thresholds
    only_in_baseline: int
    only_in_candidate: int
    base_judge: str = ""
    cand_judge: str = ""

    @property
    def same_judge(self) -> bool:
        return self.base_judge == self.cand_judge

    @property
    def regressed_cases(self) -> pd.DataFrame:
        return self.cases[self.cases["regressed"]]

    @property
    def regressed_clusters(self) -> pd.DataFrame:
        return self.clusters[self.clusters["regressed"]]

    @property
    def flips(self) -> tuple[int, int]:
        """(pass->fail, fail->pass) counts over the shared cases."""
        base, cand = self.cases["base_passed"], self.cases["cand_passed"]
        return int((base & ~cand).sum()), int((~base & cand).sum())

    @property
    def p_value(self) -> float:
        return mcnemar_p(*self.flips)

    @property
    def overall_regressed(self) -> bool:
        return self.base_pass_rate - self.cand_pass_rate > self.thresholds.pass_rate_drop

    @property
    def significant(self) -> bool:
        alpha = self.thresholds.min_significance
        return alpha is not None and self.p_value <= alpha

    @property
    def has_regression(self) -> bool:
        if self.thresholds.min_significance is not None:
            return self.overall_regressed and self.significant
        return (
            len(self.regressed_cases) > self.thresholds.max_regressed_cases
            or len(self.regressed_clusters) > 0
            or self.overall_regressed
        )

    def to_markdown(self) -> str:
        if self.has_regression:
            verdict = "REGRESSION - do not ship"
        elif self.thresholds.min_significance is not None and len(self.regressed_cases):
            verdict = "OK - no significant regression (read the regressed cases)"
        else:
            verdict = "OK - no regression"
        lines = [
            f"# Regression report: {verdict}",
            "",
            f"Baseline `{self.baseline}` vs candidate `{self.candidate}` "
            f"on {len(self.cases)} shared cases.",
            "",
        ]
        if not self.same_judge:
            lines += [
                f"> **Warning: different judges.** The baseline was judged by `{self.base_judge}` "
                f"and the candidate by `{self.cand_judge}`, so score changes may come from the "
                "judge rather than the model. Score the baseline again with the same judge.",
                "",
            ]
        lines += [
            "| | baseline | candidate |",
            "|---|---|---|",
            f"| pass rate | {self.base_pass_rate:.1%} | {self.cand_pass_rate:.1%} |",
            f"| mean score (1-5) | {self.base_mean:.2f} | {self.cand_mean:.2f} |",
            "",
        ]
        worse, better = self.flips
        alpha = self.thresholds.min_significance
        lines += [
            f"Pass/fail flips: {worse} case(s) went from pass to fail, {better} from fail to pass. "
            f"One-sided exact McNemar p = {self.p_value:.3f}"
            + (f" (gate level {alpha:g})." if alpha is not None else "."),
            "",
        ]
        if len(self.cases) < SMALL_SET:
            lines += [
                f"Small set: one case is {1 / len(self.cases):.1%} of pass rate, so a few noisy "
                "cases can look like a regression."
                + (" Consider `--min-significance 0.05`." if alpha is None else ""),
                "",
            ]
        if self.only_in_baseline or self.only_in_candidate:
            lines += [
                f"Not compared: {self.only_in_baseline} case(s) only in the baseline run, "
                f"{self.only_in_candidate} only in the candidate run.",
                "",
            ]
        lines += ["## Clusters", "", "| cluster | cases | baseline | candidate | change | |",
                  "|---|---|---|---|---|---|"]
        for c in self.clusters.itertuples():
            flag = "REGRESSED" if c.regressed else ""
            lines.append(
                f"| {c.cluster_label} | {c.n_cases} | {c.base_mean:.2f} | {c.cand_mean:.2f} "
                f"| {c.delta:+.2f} | {flag} |"
            )
        lines += ["", f"## Regressed cases ({len(self.regressed_cases)})", ""]
        for c in self.regressed_cases.itertuples():
            lines += [
                f"- **{c.case_id}** ({c.cluster_label}): {c.base_score:.0f} -> {c.cand_score:.0f}",
                f"  - prompt: {c.prompt[:160]}",
                f"  - judge: {c.cand_rationale or c.cand_error or ''}",
            ]
        return "\n".join(lines) + "\n"


def compare_runs(
    db_path: str | Path, baseline: str, candidate: str, thresholds: Thresholds | None = None
) -> RegressionReport:
    t = thresholds or Thresholds()
    with connect(db_path) as con:
        judges = dict(con.execute("SELECT run_id, judge FROM runs").fetchall())
        for run in (baseline, candidate):
            if run not in judges:
                raise ValueError(f"unknown run: {run}")
        cases = con.execute(
            """
            SELECT c.case_id, c.cluster_label, c.prompt,
                   b.score AS base_score, d.score AS cand_score,
                   b.passed AS base_passed, d.passed AS cand_passed,
                   d.output AS cand_output, d.rationale AS cand_rationale, d.error AS cand_error
            FROM results b
            JOIN results d USING (case_id)
            JOIN eval_cases c USING (case_id)
            WHERE b.run_id = ? AND d.run_id = ?
            ORDER BY c.cluster_label, c.case_id
            """,
            [baseline, candidate],
        ).df()
        counts = dict(
            con.execute(
                "SELECT run_id, count(*) FROM results WHERE run_id IN (?, ?) GROUP BY run_id",
                [baseline, candidate],
            ).fetchall()
        )
    if cases.empty:
        raise ValueError("the two runs share no cases")

    # An errored case has no score; count it as 0 so it can only hurt, never hide.
    for col in ("base_score", "cand_score"):
        cases[col] = cases[col].astype("float64").fillna(0.0)
    cases["delta"] = cases["cand_score"] - cases["base_score"]
    cases["regressed"] = (cases["base_passed"] & ~cases["cand_passed"]) | (
        cases["delta"] <= -t.case_drop
    )

    clusters = (
        cases.groupby("cluster_label")
        .agg(n_cases=("case_id", "count"), base_mean=("base_score", "mean"),
             cand_mean=("cand_score", "mean"))
        .reset_index()
    )
    clusters["delta"] = clusters["cand_mean"] - clusters["base_mean"]
    clusters["regressed"] = clusters["delta"] <= -t.cluster_drop
    clusters = clusters.sort_values("delta").reset_index(drop=True)

    return RegressionReport(
        baseline=baseline,
        candidate=candidate,
        cases=cases,
        clusters=clusters,
        base_pass_rate=float(cases["base_passed"].mean()),
        cand_pass_rate=float(cases["cand_passed"].mean()),
        base_mean=float(cases["base_score"].mean()),
        cand_mean=float(cases["cand_score"].mean()),
        thresholds=t,
        only_in_baseline=counts.get(baseline, 0) - len(cases),
        only_in_candidate=counts.get(candidate, 0) - len(cases),
        base_judge=judges[baseline],
        cand_judge=judges[candidate],
    )
