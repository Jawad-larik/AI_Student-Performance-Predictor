"""Only trusted local artifacts, no uploads or pickle. Fail closed."""

import json
from pathlib import Path

import sklearn
import skops.io as sio

from .config import CUTOFF, FEATURES
from .data import sha256
from .train import calibrated_probability


def load_bundle(path, require_release=True):
    path = Path(path)
    meta = json.loads((path / "training.json").read_text())
    artifact = path / "risk.skops"
    if (
        meta["schema_version"] != 1
        or meta["cutoff"] != CUTOFF
        or meta["features"] != FEATURES
        or meta["sklearn"] != sklearn.__version__
        or meta["artifact_sha256"] != sha256(artifact)
    ):
        raise ValueError("Incompatible or modified model bundle")
    if require_release:
        gate = json.loads((path / "release.json").read_text())
        if (
            gate.get("approved") is not True
            or gate.get("artifact_sha256") != meta["artifact_sha256"]
            or gate.get("training_sha256") != sha256(path / "training.json")
            or meta["threshold"] is None
        ):
            raise ValueError("No matching passed evaluation gate")
    if sio.get_untrusted_types(file=artifact):
        raise ValueError("Unexpected serialized types")
    return sio.load(artifact, trusted=[]), meta


def predict_demo(frame, path):
    bundle, meta = load_bundle(path)
    p = calibrated_probability(bundle["model"], bundle["calibrator"], frame)
    return p, p >= meta["threshold"]
