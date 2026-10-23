"""Evaluate all Mancala seeds and aggregate the pre-registered endpoint."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from experiment_utils import atomic_json_dump
from mancala_protocol import apply


config = apply()


def _arguments():
    parser = argparse.ArgumentParser(
        description="Run the formal Mancala saturation analysis for all seeds."
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = _arguments()
    base_dir = Path(__file__).resolve().parent
    analyzer = base_dir / "analyze_mancala_saturation.py"
    entries = []
    for seed in config.SEEDS:
        run_name = config.experiment_name(seed=seed)
        print(f"Mancala seed {seed}: {run_name}", flush=True)
        if args.dry_run:
            continue
        environment = os.environ.copy()
        environment.update({
            "AZ_GAME": "mancala",
            "AZ_SIZE": str(config.SIZE),
            "AZ_SEED": str(seed),
            "AZ_NUM_ITERS": str(config.NUM_ITERS),
        })
        subprocess.run(
            [sys.executable, "-B", str(analyzer)],
            cwd=base_dir,
            env=environment,
            check=True,
        )
        results_path = (
            base_dir / "experiments" / run_name / "evaluations" / "saturation.json"
        )
        with results_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        entries.append({
            "seed": seed,
            "run": run_name,
            "saturated": bool(result.get("saturated")),
            "onset_generation": result.get("saturation_onset_generation"),
            "confirmation_generation": result.get(
                "saturation_confirmation_generation"
            ),
        })

    if args.dry_run:
        return
    all_confirmed = all(entry["saturated"] for entry in entries)
    onsets = [entry["onset_generation"] for entry in entries if entry["saturated"]]
    prefix = config.experiment_name(seed=config.SEEDS[0]).rsplit("_seed", 1)[0]
    output_dir = base_dir / "experiments" / f"{prefix}_all_seeds"
    output = {
        "protocol": config.protocol_dict(seed=config.SEEDS[0]),
        "replication_unit": "independent_training_seed",
        "pre_registered_seeds": list(config.SEEDS),
        "reporting_rule": (
            "report every seed; aggregate onset only when all three seeds confirm; "
            "otherwise report the unconfirmed runs as right-censored at generation 200"
        ),
        "runs": entries,
        "all_seeds_confirmed": all_confirmed,
        "median_onset_generation": statistics.median(onsets) if all_confirmed else None,
        "onset_generation_range": [min(onsets), max(onsets)] if all_confirmed else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "saturation_summary.json"
    atomic_json_dump(output_path, output)
    print(f"All-seed Mancala summary: {output_path}", flush=True)


if __name__ == "__main__":
    main()
