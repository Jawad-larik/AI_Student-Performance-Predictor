"""Selection on 2013 data; sigmoid calibration and threshold on separate 2014B students."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import select_threshold
from .features import model_matrix


def candidates(seed):
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=160,
            min_samples_leaf=20,
            max_depth=8,
            class_weight="balanced",
            n_jobs=2,
            random_state=seed,
        ),
    }


def logit(prob):
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrated_probability(model, calibrator, frame):
    p = model.predict_proba(model_matrix(frame))[:, 1]
    return calibrator.predict_proba(logit(p))[:, 1] if calibrator is not None else p


def fit(parts, seed, capacity):
    scores = {}
    for name, model in candidates(seed).items():
        train, val = parts["selection_train"], parts["selection_val"]
        model.fit(model_matrix(train), train.outcome)
        scores[name] = float(
            average_precision_score(val.outcome, model.predict_proba(model_matrix(val))[:, 1])
        )
    winner = max(scores, key=scores.get)
    model = candidates(seed)[winner]
    train, cal, val = parts["train"], parts["calibration"], parts["threshold"]
    model.fit(model_matrix(train), train.outcome)
    p = model.predict_proba(model_matrix(cal))[:, 1]
    calibrator = LogisticRegression(random_state=seed).fit(logit(p), cal.outcome)
    uncal = calibrated_probability(model, None, val)
    calibrated = calibrated_probability(model, calibrator, val)
    comparison = {
        "uncalibrated_brier": float(brier_score_loss(val.outcome, uncal)),
        "calibrated_brier": float(brier_score_loss(val.outcome, calibrated)),
    }
    if comparison["calibrated_brier"] > comparison["uncalibrated_brier"]:
        calibrator = None
    prob = calibrated_probability(model, calibrator, val)
    threshold = select_threshold(val.outcome.to_numpy(), prob, capacity)
    return model, calibrator, winner, scores, comparison, threshold
