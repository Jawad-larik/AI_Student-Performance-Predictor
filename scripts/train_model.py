import argparse
import json
from pathlib import Path

import pandas as pd
import sklearn
import skops.io as sio

from student_success.config import FEATURES, load_config
from student_success.data import sha256
from student_success.split import split_cohorts
from student_success.train import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.toml")
    cfg = load_config(parser.parse_args().config)
    path = Path(cfg["processed"]) / "cohort.csv"
    parts = split_cohorts(pd.read_csv(path), cfg["seed"])
    model, calibrator, name, scores, comparison, threshold = fit(
        parts, cfg["seed"], cfg["capacity"]
    )
    out = Path(cfg["models"])
    out.mkdir(exist_ok=True)
    bundle = out / "risk.skops"
    sio.dump({"model": model, "calibrator": calibrator}, bundle)
    metadata = {
        "schema_version": 1,
        "cutoff": 28,
        "features": FEATURES,
        "sklearn": sklearn.__version__,
        "artifact_sha256": sha256(bundle),
        "cohort_sha256": sha256(path),
        "threshold": threshold,
        "selected": name,
        "selection_ap": scores,
        "calibration": comparison,
        "capacity": cfg["capacity"],
        "seed": cfg["seed"],
        "split_counts": {k: len(v) for k, v in parts.items()},
    }
    (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata)


if __name__ == "__main__":
    main()
