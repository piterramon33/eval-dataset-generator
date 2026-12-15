"""Review UI: inspect clusters, approve or edit drafted cases, compare runs.

Run with:  streamlit run app/streamlit_app.py -- --db evalgen.duckdb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evalgen.calibrate import (  # noqa: E402
    MIN_LABELS,
    compute_agreement,
    label_counts,
    labeling_queue,
    save_label,
)
from evalgen.db import connect, default_db_path, init_db  # noqa: E402
from evalgen.models import RUBRIC  # noqa: E402
from evalgen.draft import load_cases, review_case  # noqa: E402
from evalgen.regress import Thresholds, compare_runs  # noqa: E402
from evalgen.score import list_runs  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--db", default=str(default_db_path()))
DB = parser.parse_known_args()[0].db

st.set_page_config(page_title="Eval Dataset Generator", layout="wide")
init_db(DB)


def query(sql: str):
    with connect(DB) as con:
        return con.execute(sql).df()


st.title("Eval Dataset Generator")
st.caption(f"Database: `{DB}`")

counts = query(
    """
    SELECT (SELECT count(*) FROM logs) AS logs,
           (SELECT count(*) FROM clusters) AS clusters,
           (SELECT count(*) FROM eval_cases WHERE status = 'draft') AS drafts,
           (SELECT count(*) FROM eval_cases WHERE status = 'approved') AS approved,
           (SELECT count(*) FROM runs) AS runs
    """
).iloc[0]
for col, (label, value) in zip(
    st.columns(5),
    [
        ("Logs", counts.logs),
        ("Clusters", counts.clusters),
        ("Awaiting review", counts.drafts),
        ("Approved cases", counts.approved),
        ("Scoring runs", counts.runs),
    ],
):
    col.metric(label, int(value))

tab_clusters, tab_review, tab_set, tab_runs, tab_judge = st.tabs(
    ["Clusters", "Review queue", "Eval set", "Runs & regressions", "Judge check"]
)

with tab_clusters:
    clusters = query("SELECT * FROM clusters ORDER BY importance DESC")
    if clusters.empty:
        st.info("No clusters yet. Run `evalgen ingest <file>` and then `evalgen cluster`.")
    else:
        st.write(
            "Importance = 0.4 x relative volume + 0.4 x negative-feedback rate + 0.2 x error "
            "rate. The eval-set budget is spent on clusters in proportion to it."
        )
        st.bar_chart(
            clusters, x="label", y="importance", horizontal=True, sort="-importance"
        )
        st.dataframe(
            clusters,
            hide_index=True,
            column_config={
                "neg_feedback_rate": st.column_config.NumberColumn("negative feedback", format="percent"),
                "error_rate": st.column_config.NumberColumn("errors", format="percent"),
                "importance": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        chosen = st.selectbox("Sample prompts from cluster", clusters["label"])
        cid = int(clusters.loc[clusters["label"] == chosen, "cluster_id"].iloc[0])
        st.dataframe(
            query(
                f"""
                SELECT l.prompt, l.response, l.feedback, l.error
                FROM logs l JOIN log_clusters lc USING (log_id)
                WHERE lc.cluster_id = {cid} ORDER BY lc.distance LIMIT 15
                """
            ),
            hide_index=True,
        )

with tab_review:
    drafts = load_cases(DB, "draft")
    if drafts.empty:
        st.success("Nothing to review. Draft more cases with `evalgen draft`.")
    else:
        labels = {
            row.case_id: f"{row.cluster_label}  |  {row.prompt[:70]}"
            for row in drafts.itertuples()
        }
        case_id = st.selectbox(
            f"{len(drafts)} cases awaiting review", list(labels), format_func=labels.get
        )
        case = drafts.set_index("case_id").loc[case_id]

        left, right = st.columns(2)
        with left:
            st.subheader("From production")
            st.markdown("**User prompt**")
            st.text(case.prompt)
            st.markdown("**Logged response**")
            st.text(case.observed_response)
            if case.draft_notes:
                st.warning(f"Drafter's notes: {case.draft_notes}")
            st.caption(f"Drafted by `{case.drafted_by}` from log `{case.log_id}`")
        with right:
            st.subheader("Expected output")
            with st.form(f"review-{case_id}"):
                expected = st.text_area("Reference answer", case.expected_output, height=220)
                criteria = st.text_area(
                    "Grading criteria (one per line)",
                    "\n".join(json.loads(case.grading_criteria)),
                    height=140,
                )
                notes = st.text_input("Reviewer notes", case.reviewer_notes)
                approve, save, reject = st.columns(3)
                decision = None
                if approve.form_submit_button("Approve", type="primary"):
                    decision = "approved"
                if save.form_submit_button("Save draft"):
                    decision = "draft"
                if reject.form_submit_button("Reject"):
                    decision = "rejected"
            if decision:
                try:
                    review_case(DB, case_id, decision, expected, criteria.splitlines(), notes)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()

with tab_set:
    status = st.segmented_control(
        "Status", ["approved", "rejected", "draft"], default="approved"
    )
    cases = load_cases(DB, status or "approved")
    st.write(f"{len(cases)} cases")
    st.dataframe(
        cases[["case_id", "cluster_label", "prompt", "expected_output", "grading_criteria",
               "reviewer_notes", "reviewed_at"]],
        hide_index=True,
    )
    reopen = st.selectbox("Send a case back to the review queue", [None, *cases["case_id"]])
    if reopen and st.button("Reopen"):
        review_case(DB, reopen, "draft")
        st.rerun()

with tab_runs:
    runs = list_runs(DB)
    if runs.empty:
        st.info("No runs yet. Score a model with `evalgen score --model <id>`.")
    else:
        st.dataframe(runs, hide_index=True)
    if len(runs) >= 2:
        ids = list(runs["run_id"])
        c1, c2 = st.columns(2)
        baseline = c1.selectbox("Baseline", ids, index=1)
        candidate = c2.selectbox("Candidate", ids, index=0)
        if baseline == candidate:
            st.warning("Pick two different runs.")
        else:
            try:
                report = compare_runs(DB, baseline, candidate, Thresholds())
            except ValueError as exc:
                st.error(str(exc))
            else:
                if report.has_regression:
                    st.error("Regression detected: do not ship this version.")
                else:
                    st.success("No regression against the baseline.")
                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "Pass rate",
                    f"{report.cand_pass_rate:.1%}",
                    f"{(report.cand_pass_rate - report.base_pass_rate) * 100:+.1f} pts",
                )
                m2.metric(
                    "Mean score (1-5)",
                    f"{report.cand_mean:.2f}",
                    f"{report.cand_mean - report.base_mean:+.2f}",
                )
                m3.metric("Regressed cases", len(report.regressed_cases))
                st.subheader("By cluster")
                st.dataframe(report.clusters, hide_index=True)
                st.subheader("Regressed cases")
                for row in report.regressed_cases.itertuples():
                    with st.expander(
                        f"{row.cluster_label}: {row.base_score:.0f} -> {row.cand_score:.0f}  "
                        f"|  {row.prompt[:80]}"
                    ):
                        st.markdown("**Prompt**")
                        st.text(row.prompt)
                        st.markdown("**Candidate output**")
                        st.text(row.cand_output or f"(error: {row.cand_error})")
                        st.markdown("**Judge**")
                        st.text(row.cand_rationale or "")

with tab_judge:
    st.write(
        "Score a sample of a run's outputs yourself, on the judge's rubric, without seeing "
        "the judge's score. The agreement below says whether the judge can gate releases."
    )
    runs = list_runs(DB)
    if runs.empty:
        st.info("No runs yet. Score a model with `evalgen score --model <id>` first.")
    else:
        run_labels = {
            r.run_id: f"{r.run_id}  (model {r.model}, judge {r.judge})" for r in runs.itertuples()
        }
        run_id = st.selectbox("Run to label", list(run_labels), format_func=run_labels.get)
        if runs.set_index("run_id").loc[run_id, "judge"] == "stub-judge":
            st.warning(
                "This run was graded by the offline stub judge. Labeling it tests the screen, "
                "not a real judge: score a run with `--llm claude` to validate Claude."
            )
        labeled, total = label_counts(DB, run_id)
        st.progress(
            min(labeled / MIN_LABELS, 1.0),
            text=f"{labeled} of {total} outputs labeled; aim for at least {MIN_LABELS}",
        )

        queue = labeling_queue(DB, run_id)
        if queue.empty:
            st.success("Every scored output in this run is labeled.")
        else:
            item = queue.iloc[0]
            left, right = st.columns(2)
            with left:
                st.markdown(f"**User prompt** ({item.cluster_label})")
                st.text(item.prompt)
                st.markdown("**Reference answer**")
                st.text(item.expected_output)
                st.markdown("**Grading criteria**")
                for criterion in json.loads(item.grading_criteria):
                    st.markdown(f"- {criterion}")
            with right:
                st.markdown("**Output to score**")
                st.text(item.output or "")
                with st.form(f"label-{run_id}-{item.case_id}"):
                    score = st.radio(
                        "Your score",
                        sorted(RUBRIC, reverse=True),
                        index=None,
                        format_func=lambda s: f"{s} - {RUBRIC[s]}",
                    )
                    notes = st.text_input("Why (optional)")
                    labeler = st.text_input("Your name", key="labeler")
                    if st.form_submit_button("Save score", type="primary"):
                        if score is None:
                            st.error("Pick a score first.")
                        else:
                            save_label(DB, run_id, item.case_id, score, labeler, notes)
                            st.rerun()

        with st.expander("Agreement with the judge (shows the judge's scores)"):
            try:
                report = compute_agreement(DB, run_id)
            except ValueError as exc:
                st.info(str(exc))
            else:
                if report.trustworthy:
                    st.success("The judge agrees with your scores well enough to gate releases.")
                else:
                    st.error("Not validated: " + "; ".join(report.problems))
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Pass/fail agreement", f"{report.pass_agreement:.0%}")
                c2.metric(
                    "Cohen's kappa",
                    "n/a" if report.pass_kappa is None else f"{report.pass_kappa:.2f}",
                )
                c3.metric("Within one point", f"{report.within_one:.0%}")
                c4.metric("Bias (judge - you)", f"{report.bias:+.2f}")
                st.caption(
                    f"False passes (judge passed, you failed): {report.false_passes}. "
                    f"False fails: {report.false_fails}."
                )
                st.markdown("**Confusion** (rows: your score, columns: judge score)")
                st.dataframe(report.confusion)
                for d in report.disagreements.itertuples():
                    with st.expander(
                        f"You {d.human_score}, judge {d.judge_score}  |  {d.prompt[:80]}"
                    ):
                        st.markdown("**Output**")
                        st.text(d.output or "")
                        st.markdown("**Judge's rationale**")
                        st.text(d.rationale or "")
                        if d.notes:
                            st.markdown(f"**Your note:** {d.notes}")
