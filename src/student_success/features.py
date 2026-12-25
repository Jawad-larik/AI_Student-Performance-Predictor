"""Aggregate only activity observed before the fixed decision date."""

import numpy as np
import pandas as pd

from .config import CUTOFF, FEATURES, KEY


def point_in_time(eligible, chunks):
    registration = eligible[KEY + ["date_registration"]]
    observed = []
    source_rows = 0
    for chunk in chunks:
        source_rows += len(chunk)
        if chunk[KEY + ["date", "sum_click"]].isna().any().any():
            raise ValueError("Missing interaction fields; cannot establish feed integrity")
        if (chunk.sum_click < 0).any():
            raise ValueError("Negative click count")
        window = chunk.loc[chunk.date.between(0, CUTOFF - 1)].merge(
            registration, on=KEY, how="inner", validate="many_to_one"
        )
        window = window.loc[window.date.ge(window.date_registration) & window.sum_click.gt(0)]
        observed.append(window.groupby(KEY + ["date"], as_index=False).sum_click.sum())
    if source_rows == 0:
        raise ValueError("Empty activity feed; cannot infer inactivity")
    daily = (
        pd.concat(observed, ignore_index=True)
        .groupby(KEY + ["date"], as_index=False)
        .sum_click.sum()
    )
    frame = eligible[KEY].copy()
    for week in range(1, 5):
        part = daily.loc[daily.date.between((week - 1) * 7, week * 7 - 1)]
        grouped = (
            part.groupby(KEY)
            .agg(**{f"clicks_w{week}": ("sum_click", "sum"), f"days_w{week}": ("date", "nunique")})
            .reset_index()
        )
        frame = frame.merge(grouped, on=KEY, how="left", validate="one_to_one")
    last = daily.groupby(KEY).date.max().rename("last").reset_index()
    frame = frame.merge(last, on=KEY, how="left", validate="one_to_one")
    weekly = FEATURES[:8]
    frame[weekly] = frame[weekly].fillna(0).astype(int)
    frame["total_clicks"] = frame[FEATURES[:4]].sum(axis=1)
    frame["active_days"] = frame[FEATURES[4:8]].sum(axis=1)
    frame["no_activity"] = frame["last"].isna().astype(int)
    frame["days_since_click"] = (CUTOFF - 1 - frame.pop("last")).fillna(CUTOFF).astype(int)
    return frame[KEY + FEATURES]


def model_matrix(frame):
    x = frame[FEATURES].copy()
    if not np.isfinite(x.to_numpy(dtype=float)).all() or (x < 0).any().any():
        raise ValueError("Invalid feature value")
    if (x[FEATURES[4:8]] > 7).any().any() or (x.days_since_click > 28).any():
        raise ValueError("Invalid time-window feature")
    if not x.no_activity.isin([0, 1]).all():
        raise ValueError("Invalid no-activity indicator")
    if not (x[FEATURES[:4]].sum(axis=1) == x.total_clicks).all():
        raise ValueError("Inconsistent total clicks")
    if not (x[FEATURES[4:8]].sum(axis=1) == x.active_days).all():
        raise ValueError("Inconsistent active days")
    if not ((x.active_days.eq(0)) == x.no_activity.eq(1)).all():
        raise ValueError("Inconsistent no-activity indicator")
    if not (x.days_since_click.eq(28) == x.no_activity.eq(1)).all():
        raise ValueError("Inconsistent last activity")
    return x
