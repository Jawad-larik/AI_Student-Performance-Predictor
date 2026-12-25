import streamlit as st

from student_success.analytics import synthetic_profiles
from student_success.inference import predict_demo

st.title("Early warning")
st.caption("Synthetic examples only · Start of day 28 · Voluntary academic support")
profiles = synthetic_profiles()
name = st.selectbox("Demo enrollment", profiles.index)
frame = profiles.loc[[name]]
st.bar_chart(frame.iloc[:, :4].T)
st.write(f"Active days: {int(frame.active_days.iloc[0])} / 28")
try:
    p, alert = predict_demo(frame, "models")
except (OSError, ValueError, KeyError, TypeError):
    st.info(
        "Risk estimates disabled: no compatible local model with a passed evaluation gate. "
        "Engagement is descriptive only."
    )
else:
    st.metric("Estimated probability of later failure or withdrawal", f"{p[0]:.1%}")
    st.write(
        "Supportive check-in suggested" if alert[0] else "Below the frozen demonstration threshold"
    )
    st.caption("Observed engagement is not a causal explanation. No automatic action is taken.")
st.write(
    "A human adviser should consider access barriers, context and student preferences. "
    "No observed clicks does not prove disengagement."
)
