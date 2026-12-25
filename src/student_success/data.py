"""Dataset validation and point-in-time enrollment eligibility."""

import hashlib
from pathlib import Path

import pandas as pd

from .config import CUTOFF, KEY

VALID = {"Pass", "Distinction", "Fail", "Withdrawn"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_keys(frame, name):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"{name}: missing or duplicate enrollment key")


def cohort(info, registration):
    info = info[KEY + ["final_result"]].copy()
    registration = registration[KEY + ["date_registration", "date_unregistration"]].copy()
    validate_keys(info, "studentInfo")
    validate_keys(registration, "studentRegistration")
    for column in ["date_registration", "date_unregistration"]:
        registration[column] = pd.to_numeric(
            registration[column].replace("?", pd.NA), errors="raise"
        )
    frame = info.merge(registration, on=KEY, how="left", validate="one_to_one")
    reg, unreg, result = frame.date_registration, frame.date_unregistration, frame.final_result
    invalid = (
        ~result.isin(VALID)
        | reg.isna()
        | (result.eq("Withdrawn") != unreg.notna())
        | (unreg.notna() & unreg.lt(reg))
    )
    early = ~invalid & unreg.lt(CUTOFF)
    late = ~invalid & ~early & reg.ge(CUTOFF)
    eligible = frame.loc[~(invalid | early | late)].copy()
    eligible["outcome"] = eligible.final_result.isin(["Fail", "Withdrawn"]).astype(int)
    quality = {
        "input": len(frame),
        "invalid": int(invalid.sum()),
        "withdrawn_before_cutoff": int(early.sum()),
        "registered_after_cutoff": int(late.sum()),
        "eligible": len(eligible),
    }
    return eligible, quality


def read_source(raw):
    raw = Path(raw)
    names = ["studentInfo", "studentRegistration", "studentVle"]
    manifest = {name: sha256(raw / f"{name}.csv") for name in names}
    expected = {
        "studentInfo": "815fbc3e2de29f79900bc63f0345a35db62c9146afaa1d86e7107b8b3beffc60",
        "studentRegistration": "bbc87a0de1fe2a9ec6decce1ca6c1a02cf17b54ad3bdcc673fc6413b41c61d47",
        "studentVle": "52668253d876c5becbcb72185977152700cecab2942aca807fecc3dd54b937f0",
    }
    if manifest != expected:
        raise ValueError("Unexpected OULAD source revision or incomplete file; review provenance")
    info = pd.read_csv(raw / "studentInfo.csv")
    registration = pd.read_csv(raw / "studentRegistration.csv")
    eligible, quality = cohort(info, registration)
    chunks = pd.read_csv(
        raw / "studentVle.csv", usecols=KEY + ["date", "sum_click"], chunksize=350_000
    )
    return eligible, quality, manifest, chunks
