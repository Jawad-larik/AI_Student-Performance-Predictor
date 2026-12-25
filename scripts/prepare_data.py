import argparse
import json
from pathlib import Path

from student_success.analytics import cohort_summary
from student_success.config import KEY, load_config
from student_success.data import read_source
from student_success.features import point_in_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.toml")
    cfg = load_config(parser.parse_args().config)
    eligible, quality, hashes, chunks = read_source(cfg["raw"])
    features = point_in_time(eligible, chunks).merge(
        eligible[KEY + ["outcome"]], on=KEY, validate="one_to_one"
    )
    out = Path(cfg["processed"])
    out.mkdir(parents=True, exist_ok=True)
    features.to_csv(out / "cohort.csv", index=False)
    report = {
        "source": "OULAD",
        "cutoff_day": 28,
        "source_sha256": hashes,
        "quality": quality,
        "cohorts": cohort_summary(features),
    }
    p = Path(cfg["reports"])
    p.mkdir(exist_ok=True)
    (p / "data_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(quality)


if __name__ == "__main__":
    main()
