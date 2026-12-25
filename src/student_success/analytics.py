import pandas as pd

from .config import FEATURES


def synthetic_profiles():
    rows = []
    for name, clicks, days, last in [
        ("Demo A", [60, 72, 65, 81], [5, 6, 5, 6], 0),
        ("Demo B", [30, 18, 7, 0], [3, 2, 1, 0], 10),
        ("Demo C", [0, 0, 0, 0], [0, 0, 0, 0], 28),
    ]:
        rows.append(
            dict(
                zip(FEATURES, clicks + days + [sum(clicks), sum(days), last, int(sum(days) == 0)]),
                profile=name,
            )
        )
    return pd.DataFrame(rows).set_index("profile")


def cohort_summary(frame):
    return [
        {
            "presentation": str(p),
            "enrollments": len(part),
            "events": int(part.outcome.sum()),
            "mean_weekly_clicks": [float(part[f"clicks_w{i}"].mean()) for i in range(1, 5)],
        }
        for p, part in frame.groupby("code_presentation")
    ]
