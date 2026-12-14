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

from evalgen.db import connect, default_db_path, init_db  # noqa: E402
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

tab_clusters, tab_review, tab_set, tab_runs = st.tabs(
    ["Clusters", "Review queue", "Eval set", "Runs & regressions"]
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
