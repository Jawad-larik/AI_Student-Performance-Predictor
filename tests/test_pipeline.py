from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_success.analytics import synthetic_profiles
from student_success.config import FEATURES, KEY, PERIODS
from student_success.data import cohort
from student_success.evaluate import metrics, paired_bootstrap, select_threshold
from student_success.features import model_matrix, point_in_time
from student_success.inference import load_bundle
from student_success.legacy import grade
from student_success.split import split_cohorts

FIX = Path("data/fixtures")


def frames():
    return [
        pd.read_csv(FIX / f"{n}.csv") for n in ["studentInfo", "studentRegistration", "studentVle"]
    ]


def test_eligibility():
    info, reg, _ = frames()
    eligible, quality = cohort(info, reg)
    assert set(eligible.id_student) == {1, 3, 5}
    assert quality == {
        "input": 5,
        "invalid": 0,
        "withdrawn_before_cutoff": 1,
        "registered_after_cutoff": 1,
        "eligible": 3,
    }
    assert eligible.set_index("id_student").outcome.to_dict() == {1: 0, 3: 1, 5: 0}


def test_feature_boundaries_and_future_invariance():
    info, reg, vle = frames()
    eligible, _ = cohort(info, reg)
    expected = point_in_time(eligible, [vle]).set_index("id_student")
    modified = vle.copy()
    modified.loc[modified.date >= 28, "sum_click"] = 10**6
    pd.testing.assert_frame_equal(
        expected, point_in_time(eligible, [modified]).set_index("id_student")
    )
    assert expected.loc[1, "total_clicks"] == 5
    assert expected.loc[1, "active_days"] == 2
    assert expected.loc[5, "no_activity"] == 1
    assert expected.loc[5, "days_since_click"] == 28
    eligible["outcome"] = 1 - eligible.outcome
    pd.testing.assert_frame_equal(expected, point_in_time(eligible, [vle]).set_index("id_student"))
    assert list(model_matrix(expected).columns) == FEATURES


def test_invalid_feed_and_duplicate():
    info, reg, vle = frames()
    eligible, _ = cohort(info, reg)
    with pytest.raises(ValueError):
        point_in_time(eligible, [vle.iloc[:0]])
    with pytest.raises(ValueError):
        cohort(pd.concat([info, info]), reg)


def test_split():
    rows = []
    for i, period in enumerate(PERIODS):
        for j in range(80):
            rows.append({"code_presentation": period, "id_student": i * 100 + j, "outcome": j % 2})
    # Repeated student across periods is purged from development.
    rows.append({"code_presentation": "2013B", "id_student": 300, "outcome": 1})
    parts = split_cohorts(pd.DataFrame(rows))
    names = ["train", "calibration", "threshold", "test"]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert set(parts[a].id_student).isdisjoint(parts[b].id_student)
    assert set(parts["selection_train"].code_presentation) == {"2013B"}
    assert set(parts["selection_val"].code_presentation) == {"2013J"}


def test_metrics_and_ties():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.6, 0.1])
    t = select_threshold(y, p, 0.5)
    assert t == 0.9
    result = metrics(y, p, t)
    assert result["confusion_matrix"] == [[2, 0], [1, 1]]
    assert select_threshold(y, np.ones(4), 0.5) is None
    ci = paired_bootstrap(y, p, p, [1, 2, 3, 4], 20, 42)
    assert ci["lower"] == ci["upper"] == 0


@pytest.mark.parametrize(
    "score,category", [(59.99, "Low"), (60, "Medium"), (80, "Medium"), (80.01, "High")]
)
def test_legacy(score, category):
    assert grade(score, score, score)[1] == category


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError):
        grade(-1, 50, 50)
    with pytest.raises(OSError):
        load_bundle(tmp_path)
    p = synthetic_profiles()
    p.loc["Demo A", "active_days"] = 99
    with pytest.raises(ValueError):
        model_matrix(p)


def test_feature_allowlist():
    profiles = synthetic_profiles()
    profiles["final_result"] = "Fail"
    profiles[KEY[2]] = 123
    assert list(model_matrix(profiles).columns) == FEATURES


def test_artifact_tamper(tmp_path):
    import json

    import sklearn
    import skops.io as sio
    from sklearn.linear_model import LogisticRegression

    from student_success.data import sha256

    frame = synthetic_profiles()
    model = LogisticRegression().fit(model_matrix(frame), [0, 1, 1])
    artifact = tmp_path / "risk.skops"
    sio.dump({"model": model, "calibrator": None}, artifact)
    meta = {
        "schema_version": 1,
        "cutoff": 28,
        "features": FEATURES,
        "sklearn": sklearn.__version__,
        "artifact_sha256": sha256(artifact),
        "threshold": 0.7,
    }
    training = tmp_path / "training.json"
    training.write_text(json.dumps(meta))
    with pytest.raises(OSError):
        load_bundle(tmp_path)
    (tmp_path / "release.json").write_text(
        json.dumps(
            {
                "approved": True,
                "artifact_sha256": sha256(artifact),
                "training_sha256": sha256(training),
            }
        )
    )
    bundle, checked = load_bundle(tmp_path)
    assert checked["threshold"] == 0.7
    assert bundle["model"].predict_proba(model_matrix(frame)).shape == (3, 2)
    artifact.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        load_bundle(tmp_path)
