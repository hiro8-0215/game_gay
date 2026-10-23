"""Run fixed-anchor post-hoc evaluation for a selectable condition matrix.

The selected conditions are evaluated sequentially.  Each condition delegates
to ``analyze_multiseed_latest_vs_history.py``, which in turn delegates each
model comparison to the canonical single-run analyzer.  Evaluation rules and
saved-result validation therefore remain unchanged.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import config


BOARD_SIZES = (4, 6, 8)


def _arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate one, seed-42-only, all-nine, or custom conditions."
    )
    parser.add_argument(
        "--scope",
        choices=("one", "seed42", "all9", "custom"),
        required=True,
        help=(
            "one=one size/seed; seed42=4/6/8 with seed 42; "
            "all9=4/6/8 x 42/43/44; custom=cross product of --sizes/--seeds"
        ),
    )
    parser.add_argument("--size", type=int, default=4, help="Size for scope=one.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for scope=one.")
    parser.add_argument("--sizes", type=int, nargs="+", help="Sizes for scope=custom.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Seeds for scope=custom.")
    parser.add_argument(
        "--anchor-generation",
        default="latest",
        help="One generation shared by all selected conditions, or latest per size.",
    )
    parser.add_argument(
        "--step",
        default="auto",
        help="History interval, or auto (4x4=1; 6x6/8x8=5).",
    )
    parser.add_argument("--start-generation", type=int, default=0)
    parser.add_argument("--end-generation", type=int, default=None)
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--sims", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and data availability without starting evaluation.",
    )
    return parser.parse_args()


def _unique(values, label):
    result = tuple(values)
    if not result or len(result) != len(set(result)):
        raise ValueError(f"{label} must be non-empty and contain no duplicates")
    return result


def _condition_groups(args):
    if args.scope == "one":
        sizes = (args.size,)
        seeds = (args.seed,)
    elif args.scope == "seed42":
        sizes = BOARD_SIZES
        seeds = (42,)
    elif args.scope == "all9":
        sizes = BOARD_SIZES
        seeds = tuple(config.SEEDS)
    else:
        if args.sizes is None or args.seeds is None:
            raise ValueError("scope=custom requires both --sizes and --seeds")
        sizes = _unique(args.sizes, "--sizes")
        seeds = _unique(args.seeds, "--seeds")

    invalid_sizes = sorted(set(sizes) - set(BOARD_SIZES))
    invalid_seeds = sorted(set(seeds) - set(config.SEEDS))
    if invalid_sizes:
        raise ValueError(f"Unsupported Othello sizes: {invalid_sizes}")
    if invalid_seeds:
        raise ValueError(f"Unregistered seeds: {invalid_seeds}")
    return tuple((size, tuple(seeds)) for size in sizes)


def _validate_args(args):
    if args.start_generation < 0:
        raise ValueError("--start-generation cannot be negative")
    if args.end_generation is not None and args.end_generation < args.start_generation:
        raise ValueError("--end-generation must not be smaller than --start-generation")
    if args.step != "auto":
        try:
            step = int(args.step)
        except ValueError as exc:
            raise ValueError("--step must be auto or a positive integer") from exc
        if step <= 0:
            raise ValueError("--step must be auto or a positive integer")
    if args.games is not None and (args.games <= 0 or args.games % 2):
        raise ValueError("--games must be a positive even number")
    if args.sims is not None and args.sims <= 0:
        raise ValueError("--sims must be positive")


def _run_dir(base_dir, size, seed):
    return base_dir / "experiments" / config.experiment_name(
        game="othello", size=size, seed=seed
    )


def _preflight(base_dir, groups, anchor):
    missing_runs = []
    missing_anchors = []
    numeric_anchor = None
    if str(anchor).lower() != "latest":
        try:
            numeric_anchor = int(anchor)
        except ValueError as exc:
            raise ValueError(
                "--anchor-generation must be an integer or latest"
            ) from exc
    rows = []
    for size, seeds in groups:
        for seed in seeds:
            run_dir = _run_dir(base_dir, size, seed)
            exists = run_dir.is_dir()
            checkpoint_count = len(list(run_dir.glob("checkpoint_*.pth.tar"))) if exists else 0
            anchor_exists = (
                exists
                and (
                    numeric_anchor is None
                    or (run_dir / f"checkpoint_{numeric_anchor}.pth.tar").is_file()
                )
            )
            rows.append((size, seed, run_dir, checkpoint_count, anchor_exists))
            if not exists or checkpoint_count == 0:
                missing_runs.append((size, seed, run_dir))
            elif not anchor_exists:
                missing_anchors.append((size, seed, numeric_anchor))
    return rows, missing_runs, missing_anchors


def _print_plan(args, groups, rows):
    condition_count = sum(len(seeds) for _, seeds in groups)
    print("Fixed-anchor evaluation plan", flush=True)
    print(f"  scope: {args.scope}", flush=True)
    print(f"  conditions: {condition_count}", flush=True)
    print(f"  anchor: {args.anchor_generation}", flush=True)
    print(f"  history step: {args.step}", flush=True)
    for size, seed, run_dir, checkpoint_count, anchor_exists in rows:
        state = "ready" if checkpoint_count and anchor_exists else "missing"
        print(
            f"  [{state}] {size}x{size}, seed {seed}: "
            f"{checkpoint_count} checkpoints - {run_dir.name}",
            flush=True,
        )


def _stop_child(child):
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def _run_groups(base_dir, groups, args):
    entrypoint = base_dir / "analyze_multiseed_latest_vs_history.py"
    for index, (size, seeds) in enumerate(groups, start=1):
        print("", flush=True)
        print(
            f"===== [{index}/{len(groups)}] {size}x{size}, seeds {list(seeds)} =====",
            flush=True,
        )
        command = [
            sys.executable,
            "-B",
            str(entrypoint),
            "--anchor-generation", str(args.anchor_generation),
            "--start-generation", str(args.start_generation),
            "--seeds", *[str(seed) for seed in seeds],
        ]
        if args.step != "auto":
            command.extend(["--step", str(int(args.step))])
        if args.end_generation is not None:
            command.extend(["--end-generation", str(args.end_generation)])
        if args.games is not None:
            command.extend(["--games", str(args.games)])
        if args.sims is not None:
            command.extend(["--sims", str(args.sims)])
        if args.force:
            command.append("--force")
        if args.plot_only:
            command.append("--plot-only")

        environment = os.environ.copy()
        environment.update({
            "AZ_GAME": "othello",
            "AZ_SIZE": str(size),
            "AZ_4X4_EVERY_GEN_CHECKPOINTS": "on",
        })
        child = subprocess.Popen(command, cwd=base_dir, env=environment)
        try:
            return_code = child.wait()
        except KeyboardInterrupt:
            print("Stopping active evaluation safely...", flush=True)
            _stop_child(child)
            raise
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, child.args)


def main():
    args = _arguments()
    _validate_args(args)
    groups = _condition_groups(args)
    base_dir = Path(__file__).resolve().parent
    rows, missing_runs, missing_anchors = _preflight(
        base_dir, groups, args.anchor_generation
    )
    _print_plan(args, groups, rows)
    if args.dry_run:
        return
    if missing_runs:
        details = "\n".join(
            f"  {size}x{size}, seed {seed}: {path}"
            for size, seed, path in missing_runs
        )
        raise FileNotFoundError(
            "Selected experiment data are incomplete. Missing runs:\n" + details
        )
    if missing_anchors:
        details = "\n".join(
            f"  {size}x{size}, seed {seed}: checkpoint_{anchor}.pth.tar"
            for size, seed, anchor in missing_anchors
        )
        raise FileNotFoundError("Selected anchor is missing:\n" + details)
    _run_groups(base_dir, groups, args)
    print("\nAll selected fixed-anchor evaluations completed.", flush=True)


if __name__ == "__main__":
    main()
