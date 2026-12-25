import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from student_success.config import load_config
from student_success.data import sha256
from student_success.evaluate import calibration, metrics, paired_bootstrap, subgroup_metrics
from student_success.inference import load_bundle
from student_success.split import split_cohorts
from student_success.train import calibrated_probability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.toml")
    cfg = load_config(parser.parse_args().config)
    out = Path(cfg["models"])
    # Disable stale release before evaluating a new artifact.
    (out / "release.json").write_text('{"approved": false}\n')
    bundle, meta = load_bundle(out, require_release=False)
    path = Path(cfg["processed"]) / "cohort.csv"
    if sha256(path) != meta["cohort_sha256"] or cfg["seed"] != meta["seed"]:
        raise ValueError("Evaluation cohort/config does not match training")
    parts = split_cohorts(pd.read_csv(path), cfg["seed"])
    test, val = parts["test"], parts["threshold"]
    prob = calibrated_probability(bundle["model"], bundle["calibrator"], test)
    val_prob = calibrated_probability(bundle["model"], bundle["calibrator"], val)
    threshold = meta["threshold"]
    result, dev = metrics(test.outcome, prob, threshold), metrics(val.outcome, val_prob, threshold)
    baseline = -test.clicks_w4.to_numpy()
    constant = np.full(len(test), parts["train"].outcome.mean())
    prevalence_ap = float(test.outcome.mean())
    rule_ap = float(average_precision_score(test.outcome, baseline))
    # Compare to both baselines; choose stronger using observed holdout AP only for gate, not fitting.
    stronger = baseline if rule_ap >= prevalence_ap else constant
    interval = paired_bootstrap(
        test.outcome, prob, stronger, test.id_student, cfg["bootstrap_reps"], cfg["seed"]
    )
    checks = {
        "beats_baselines": result["average_precision"] > max(prevalence_ap, rule_ap),
        "paired_ci_positive": interval["lower"] > 0,
        "brier_beats_training_prevalence": result["brier"]
        < float(np.mean((test.outcome.to_numpy() - constant) ** 2)),
        "threshold_exists": threshold is not None,
        "validation_capacity": dev["alert_fraction"] <= meta["capacity"],
        "holdout_capacity": result["alert_fraction"] <= meta["capacity"],
        "nonzero_precision_recall": result["precision"] > 0 and result["recall"] > 0,
    }
    precision, recall, _ = precision_recall_curve(test.outcome, prob)
    # Sample plot points to avoid publishing per-record detail.
    indexes = np.linspace(0, len(precision) - 1, min(101, len(precision))).astype(int)
    report = {
        "protocol": "day-28; temporal and student-disjoint",
        "holdout": result,
        "threshold_validation": dev,
        "threshold": threshold,
        "baseline_ap": {"prevalence": prevalence_ap, "low_week4_clicks": rule_ap},
        "paired_ap_difference_95ci": interval,
        "calibration_bins": calibration(test.outcome, prob),
        "pr_curve": [
            {"recall": float(recall[i]), "precision": float(precision[i])} for i in indexes
        ],
        "module_audit": subgroup_metrics(test, prob, threshold, "code_module"),
        "model": meta["selected"],
        "selection_ap": meta["selection_ap"],
        "calibration_comparison": meta["calibration"],
        "split_counts": meta["split_counts"],
        "checks": checks,
        "release_gate_passed": all(checks.values()),
    }
    # The evaluation gate is necessary; human approval is separately required for real deployment.
    (Path(cfg["reports"]) / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "release.json").write_text(
        json.dumps(
            {
                "approved": all(checks.values()),
                "artifact_sha256": meta["artifact_sha256"],
                "training_sha256": sha256(out / "training.json"),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "holdout",
                    "baseline_ap",
                    "paired_ap_difference_95ci",
                    "checks",
                    "release_gate_passed",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
