import streamlit as st

from student_success.legacy import grade

st.title("Legacy grade explorer")
st.caption("Deterministic grade calculation, not future performance prediction.")
if st.button("Reset inputs"):
    for key in ["math", "reading", "writing"]:
        st.session_state[key] = 50
math = st.slider("Math score", 0, 100, 50, key="math")
reading = st.slider("Reading score", 0, 100, 50, key="reading")
writing = st.slider("Writing score", 0, 100, 50, key="writing")
average, category = grade(math, reading, writing)
st.metric("Mean score", f"{average:.2f}")
st.metric("Performance category", category)
st.download_button(
    "Download grade result (CSV)",
    f"math_score,reading_score,writing_score,average,category\n"
    f"{math},{reading},{writing},{average:.6f},{category}\n",
    "grade_result.csv",
    "text/csv",
)
