import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.title("Model evidence")
path = Path("reports/evaluation.json")
if not path.is_file():
    st.info("No real-data evaluation has been published.")
else:
    report = json.loads(path.read_text())
    st.caption("Chronologically held-out OULAD 2014J; students isolated across final splits.")
    if report["release_gate_passed"]:
        st.success("Offline evaluation gate passed")
    else:
        st.warning("Evaluation gate did not pass. Individual risk estimates remain disabled.")
    m = report["holdout"]
    cols = st.columns(3)
    cols[0].metric("Average precision", f"{m['average_precision']:.3f}")
    cols[1].metric("Recall", f"{m['recall']:.3f}")
    cols[2].metric("Precision", f"{m['precision']:.3f}")
    st.write("Precision–recall curve")
    st.line_chart(pd.DataFrame(report["pr_curve"]), x="recall", y="precision")
    st.write("Calibration")
    st.scatter_chart(
        pd.DataFrame(report["calibration_bins"]), x="mean_probability", y="event_rate", size="n"
    )
    st.write("Confusion matrix (rows actual; columns predicted)")
    st.dataframe(
        pd.DataFrame(
            m["confusion_matrix"], index=["No event", "Event"], columns=["No alert", "Alert"]
        )
    )
    st.write("Baselines and evaluation checks")
    st.json(
        {
            "baseline_ap": report["baseline_ap"],
            "paired_ci": report["paired_ap_difference_95ci"],
            "checks": report["checks"],
        }
    )
    st.write("Module audit")
    st.dataframe(pd.DataFrame(report["module_audit"]))
st.caption(
    "Historic UK distance-learning data; not validated for Pakistani institutions. "
    "No causal or intervention-effect claim."
)
