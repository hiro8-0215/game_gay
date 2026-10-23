"""Rebuild Mancala saturation and generation-zero diagnostic results."""

from __future__ import annotations

import json
from pathlib import Path

from mancala_protocol import apply


apply()

import analyze_saturation
import saturator
from experiment_utils import ExperimentLock
from mancala_manifest import validate_current_sources
from mancala_native import evaluate_pair
from mancala_saturator import MancalaSaturationDetector


analyze_saturation.SaturationDetector = MancalaSaturationDetector
saturator.evaluate_pair = evaluate_pair


def main():
    base_dir = Path(__file__).resolve().parent
    run_dir = base_dir / "experiments" / analyze_saturation.config.experiment_name()
    manifest_path = run_dir / "run_config.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Mancala run manifest does not exist: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    validate_current_sources(base_dir, manifest)
    with ExperimentLock(base_dir / "experiments" / ".fixed_protocol_training.lock"):
        analyze_saturation.main()


if __name__ == "__main__":
    main()
