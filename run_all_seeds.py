"""Run every pre-registered seed sequentially for one selected game/size."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import config


def _arguments():
    parser = argparse.ArgumentParser(
        description="Train all registered seeds sequentially for AZ_GAME/AZ_SIZE."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the seed execution plan without starting training.",
    )
    return parser.parse_args()


def _stop_child(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def main():
    args = _arguments()
    base_dir = Path(__file__).resolve().parent
    entrypoint = base_dir / "run_experiment.py"
    seeds = tuple(config.SEEDS)

    print(
        f"Sequential seed run: game={config.GAME}, size={config.SIZE}, "
        f"stop_generation={config.NUM_ITERS}, seeds={list(seeds)}",
        flush=True,
    )
    if args.dry_run:
        for seed in seeds:
            print(f"  seed {seed}: {config.experiment_name(seed=seed)}")
        return

    for index, seed in enumerate(seeds, start=1):
        print("", flush=True)
        print(
            f"===== [{index}/{len(seeds)}] Starting seed {seed} "
            f"through generation {config.NUM_ITERS} =====",
            flush=True,
        )
        environment = os.environ.copy()
        environment.update({
            "AZ_GAME": config.GAME,
            "AZ_SIZE": str(config.SIZE),
            "AZ_SEED": str(seed),
            "AZ_NUM_ITERS": str(config.NUM_ITERS),
            "AZ_ONLINE_EVAL": "on" if config.ONLINE_EVALUATION else "off",
            "AZ_4X4_EVERY_GEN_CHECKPOINTS": (
                "on" if config.FOUR_BY_FOUR_EVERY_GEN_CHECKPOINTS else "off"
            ),
            # A batch target is a minimum common generation.  A seed already
            # beyond it must be skipped rather than blocking the remaining
            # seeds.  Direct one-seed runs retain strict lower-target checks.
            "AZ_BATCH_ALLOW_PAST_TARGET": "1",
        })
        child = subprocess.Popen(
            [sys.executable, "-B", str(entrypoint)],
            cwd=base_dir,
            env=environment,
        )
        try:
            return_code = child.wait()
        except KeyboardInterrupt:
            print(f"Stopping active seed {seed} safely...", flush=True)
            _stop_child(child)
            raise
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, child.args)
        print(f"===== Seed {seed} finished or already at target =====", flush=True)

    print("", flush=True)
    print(
        f"All seeds completed through generation {config.NUM_ITERS}: {list(seeds)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
