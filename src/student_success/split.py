"""No student appears across the final training, calibration, threshold, test partitions."""

import numpy as np

from .config import PERIODS


def split_cohorts(frame, seed=42):
    if set(frame.code_presentation) != set(PERIODS):
        raise ValueError("Unexpected presentation coverage")
    test = frame[frame.code_presentation.eq("2014J")].copy()
    dev = frame[~frame.id_student.isin(test.id_student)]
    late = dev[dev.code_presentation.eq("2014B")].copy()
    ids = np.sort(late.id_student.unique())
    ids = np.random.default_rng(seed).permutation(ids)
    cal = late[late.id_student.isin(ids[: len(ids) // 2])].copy()
    threshold = late[~late.id_student.isin(cal.id_student)].copy()
    train = dev[
        dev.code_presentation.isin(PERIODS[:2]) & ~dev.id_student.isin(late.id_student)
    ].copy()
    selection_val = train[train.code_presentation.eq("2013J")].copy()
    selection_train = train[
        train.code_presentation.eq("2013B") & ~train.id_student.isin(selection_val.id_student)
    ].copy()
    parts = {
        "train": train,
        "calibration": cal,
        "threshold": threshold,
        "test": test,
        "selection_train": selection_train,
        "selection_val": selection_val,
    }
    for name, part in parts.items():
        if part.empty or part.outcome.nunique() != 2:
            raise ValueError(f"Insufficient class support in {name}")
    names = ["train", "calibration", "threshold", "test"]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if set(parts[a].id_student) & set(parts[b].id_student):
                raise ValueError("Student overlap")
    return parts
