"""Run one pre-registered Mancala external-validity condition."""

from __future__ import annotations

from mancala_protocol import apply


apply()

import run_experiment
import mancala_saturator
import saturator
from mancala_manifest import write_or_validate_manifest
from mancala_native import MancalaCoach, evaluate_pair
from mancala_saturator import MancalaSaturationDetector


# Inject only inside this dedicated process.  The fixed-v4 Othello entry point
# and its immutable source files remain untouched.
run_experiment._write_or_validate_manifest = write_or_validate_manifest
run_experiment.SaturationDetector = MancalaSaturationDetector
run_experiment.Coach = MancalaCoach
saturator.evaluate_pair = evaluate_pair
mancala_saturator.evaluate_pair = evaluate_pair


def main():
    run_experiment.main()


if __name__ == "__main__":
    main()
