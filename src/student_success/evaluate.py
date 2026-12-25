"""Frozen holdout evaluation and capacity-aware policy."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_threshold(y, prob, capacity):
    # One probability cut; no arbitrary tie-breaking or use of test outcomes.
    order = np.argsort(-prob, kind="stable")
    scores, labels = prob[order], np.asarray(y)[order]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    candidates = [i for i in ends if (i + 1) / len(y) <= capacity]
    if not candidates:
        return None
    positives = np.cumsum(labels)
    best = max(candidates, key=lambda i: (positives[i], positives[i] / (i + 1), -i))
    return float(scores[best])


def metrics(y, prob, threshold):
    y, prob = np.asarray(y), np.asarray(prob)
    pred = prob >= threshold if threshold is not None else np.zeros(len(y), dtype=bool)
    return {
        "n": len(y),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "alert_fraction": float(pred.mean()),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def paired_bootstrap(y, score, baseline, groups, reps, seed):
    y, score, baseline = map(np.asarray, (y, score, baseline))
    _, inverse = np.unique(groups, return_inverse=True)
    group_rows = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        idx = np.concatenate(
            [group_rows[i] for i in rng.integers(len(group_rows), size=len(group_rows))]
        )
        if np.unique(y[idx]).size < 2:
            continue
        deltas.append(
            average_precision_score(y[idx], score[idx])
            - average_precision_score(y[idx], baseline[idx])
        )
    if not deltas:
        raise ValueError("No valid bootstrap samples")
    return {
        "lower": float(np.quantile(deltas, 0.025)),
        "upper": float(np.quantile(deltas, 0.975)),
        "valid": len(deltas),
        "invalid": reps - len(deltas),
    }


def calibration(y, prob):
    bins = np.minimum((np.asarray(prob) * 10).astype(int), 9)
    return [
        {
            "bin": i,
            "n": int((bins == i).sum()),
            "mean_probability": float(np.asarray(prob)[bins == i].mean()),
            "event_rate": float(np.asarray(y)[bins == i].mean()),
        }
        for i in range(10)
        if (bins == i).any()
    ]


def subgroup_metrics(frame, prob, threshold, column):
    results = []
    for group, part in frame.assign(probability=prob).groupby(column):
        if len(part) < 30 or min(part.outcome.sum(), len(part) - part.outcome.sum()) < 10:
            results.append({"group": str(group), "suppressed": True})
        else:
            results.append(
                {"group": str(group), **metrics(part.outcome, part.probability, threshold)}
            )
    return results
