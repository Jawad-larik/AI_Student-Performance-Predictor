import tomllib
from pathlib import Path

KEY = ["code_module", "code_presentation", "id_student"]
CUTOFF = 28
FEATURES = [
    *(f"clicks_w{i}" for i in range(1, 5)),
    *(f"days_w{i}" for i in range(1, 5)),
    "total_clicks",
    "active_days",
    "days_since_click",
    "no_activity",
]
PERIODS = ["2013B", "2013J", "2014B", "2014J"]


def load_config(path):
    with Path(path).open("rb") as f:
        config = tomllib.load(f)
    if config["cutoff"] != CUTOFF or not 0 < config["capacity"] < 1:
        raise ValueError("Fixed day-28 protocol and valid capacity required")
    return config
