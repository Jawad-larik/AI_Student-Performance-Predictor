import json
from pathlib import Path

import pandas as pd
import streamlit as st

from student_success.analytics import synthetic_profiles

st.title("Academic analytics")
report = Path("reports/data_summary.json")
if report.is_file():
    data = json.loads(report.read_text())
    st.caption("Historical OULAD cohort aggregates — not current student monitoring.")
    cohorts = pd.DataFrame(data["cohorts"])
    selected = st.multiselect(
        "Course presentations", cohorts.presentation.tolist(), default=cohorts.presentation.tolist()
    )
    cohorts = cohorts[cohorts.presentation.isin(selected)]
    if not cohorts.empty:
        st.metric("Eligible enrollments", int(cohorts.enrollments.sum()))
        st.metric("Later failure or withdrawal", int(cohorts.events.sum()))
        st.bar_chart(cohorts.set_index("presentation")[["enrollments", "events"]])
        weekly = pd.DataFrame(
            cohorts.mean_weekly_clicks.tolist(),
            index=cohorts.presentation,
            columns=["Week 1", "Week 2", "Week 3", "Week 4"],
        )
        st.line_chart(weekly.T)
    st.subheader("Cohort eligibility")
    st.json(data["quality"])
else:
    st.info("Historical aggregate report unavailable. Generate it using the documented pipeline.")
st.subheader("Illustrative engagement profiles")
st.caption("Hand-authored synthetic examples, not actual students.")
st.bar_chart(synthetic_profiles().iloc[:, :4].T)
