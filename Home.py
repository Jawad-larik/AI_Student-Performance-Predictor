import streamlit as st

st.set_page_config(page_title="Student Success Analytics", page_icon="🎓", layout="wide")
st.title("Student Success Analytics & Early Warning System")
st.caption("Educational analytics research prototype · Muhammad Jawad Larik")
st.info(
    "Historical aggregate research and synthetic individual examples only. "
    "Not for grading, admissions, discipline or automatic intervention."
)
st.markdown(
    "Explore engagement and historical outcomes, investigate an early-warning "
    "model evaluated at the start of day 28, or classify existing grades."
)
a, b, c = st.columns(3)
a.metric("Observation window", "28 days")
b.metric("Prediction point", "Day 28")
c.metric("Individual demo", "Synthetic")
st.page_link("pages/1_Analytics.py", label="Academic analytics")
st.page_link("pages/2_Early_Warning.py", label="Early warning")
st.page_link("pages/3_Model_Evidence.py", label="Model evidence")
st.page_link("pages/4_Legacy_Grade_Explorer.py", label="Legacy grade explorer")
st.caption("Original PITP project history preserved. [Portfolio](https://jawadlarik.vercel.app/)")
