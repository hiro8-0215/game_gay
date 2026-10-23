"""Evaluate exactly one saved Othello generation pair.

This is a quick diagnostic, not the five-comparison saturation decision.  It
delegates the actual paired-opening evaluation to
``analyze_latest_vs_history.py`` so the MCTS, colour swap, scoring and
confidence-interval implementation remain identical to the fixed-anchor
analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one specified Othello checkpoint against another."
    )
    parser.add_argument("--size", type=int, choices=(4, 6, 8), default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--new-generation",
        default="latest",
        help="New/anchor generation number, or 'latest'.",
    )
    parser.add_argument("--old-generation", type=int, required=True)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _checkpoint_generations(run_dir: Path) -> list[int]:
    generations: list[int] = []
    for path in run_dir.glob("checkpoint_*.pth.tar"):
        match = re.fullmatch(r"checkpoint_(\d+)\.pth\.tar", path.name)
        if match:
            generations.append(int(match.group(1)))
    return sorted(generations)


def _resolve_new_generation(value: str, generations: list[int]) -> int:
    if value.lower() == "latest":
        return generations[-1]
    try:
        generation = int(value)
    except ValueError as exc:
        raise ValueError("--new-generation must be an integer or 'latest'") from exc
    if generation not in generations:
        raise FileNotFoundError(f"checkpoint_{generation}.pth.tar does not exist")
    return generation


def main() -> int:
    args = _arguments()
    if args.old_generation < 0:
        raise ValueError("--old-generation cannot be negative")
    if args.games <= 0 or args.games % 2:
        raise ValueError("--games must be a positive even number")

    base_dir = Path(__file__).resolve().parent
    environment = os.environ.copy()
    environment.update({
        "AZ_GAME": "othello",
        "AZ_SIZE": str(args.size),
        "AZ_SEED": str(args.seed),
        "AZ_4X4_EVERY_GEN_CHECKPOINTS": "on" if args.size == 4 else "off",
    })

    # Import after selecting the requested condition.  The analyzer child gets
    # the same environment, so its manifest identity check remains authoritative.
    os.environ.update(environment)
    import config

    run_dir = base_dir / "experiments" / config.experiment_name()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory does not exist: {run_dir}")
    generations = _checkpoint_generations(run_dir)
    if not generations:
        raise FileNotFoundError(f"No checkpoint files found in {run_dir}")
    new_generation = _resolve_new_generation(args.new_generation, generations)
    if args.old_generation not in generations:
        raise FileNotFoundError(
            f"checkpoint_{args.old_generation}.pth.tar does not exist"
        )

    tag = f"pair_g{args.old_generation:06d}_{args.games}games"
    command = [
        sys.executable,
        "-B",
        str(base_dir / "analyze_latest_vs_history.py"),
        "--anchor-generation",
        str(new_generation),
        "--start-generation",
        str(args.old_generation),
        "--end-generation",
        str(args.old_generation),
        "--step",
        "1",
        "--games",
        str(args.games),
        "--analysis-tag",
        tag,
    ]
    if args.force:
        command.append("--force")

    print(
        f"Othello {args.size}x{args.size} seed{args.seed}: "
        f"Gen {new_generation} vs Gen {args.old_generation}, "
        f"{args.games} games",
        flush=True,
    )
    print(f"Run directory: {run_dir}", flush=True)
    if args.dry_run:
        print("Dry run; no games were evaluated.", flush=True)
        return 0

    subprocess.run(command, cwd=base_dir, env=environment, check=True)

    stem = f"latest_vs_history_anchor_{new_generation:06d}_{tag}"
    json_path = run_dir / "evaluations" / f"{stem}.json"
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records", [])
    if len(records) != 1:
        raise RuntimeError(f"Expected exactly one pair result in {json_path}")
    record = records[0]
    print("Pair evaluation result:", flush=True)
    print(
        f"  Gen {new_generation}: {record['anchor_wins']} wins; "
        f"Gen {args.old_generation}: {record['opponent_wins']} wins; "
        f"draws: {record['draws']}",
        flush=True,
    )
    print(
        f"  newer-model score rate: {record['anchor_score_rate']:.1%}; "
        f"95% CI: {record['confidence_low']:.1%}–{record['confidence_high']:.1%}",
        flush=True,
    )
    print(
        "  pair-level equivalent to newer model: "
        f"{record['equivalent_to_anchor']}",
        flush=True,
    )
    print(f"  JSON: {json_path}", flush=True)
    print(f"  CSV:  {run_dir / 'evaluations' / f'{stem}.csv'}", flush=True)
    print(f"  PNG:  {run_dir / f'{stem}.png'}", flush=True)
    print(
        "This one pair is a quick diagnostic. Formal saturation still requires "
        "five consecutive rolling comparisons and the known-result gate.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
