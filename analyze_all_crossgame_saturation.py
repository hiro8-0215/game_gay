"""Run formal post-hoc saturation analysis for selected cross-game runs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


SEEDS = (42, 43, 44)
ALL_CONDITIONS = (("connect4", 7), ("hex", 4), ("hex", 6), ("hex", 8))


def _arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate one or all Connect Four/Hex training conditions sequentially."
    )
    parser.add_argument("--scope", choices=("all", "one"), default="all")
    parser.add_argument("--game", choices=("connect4", "hex"))
    parser.add_argument("--size", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _conditions(args):
    if args.scope == "all":
        if args.game is not None or args.size is not None or args.seed is not None:
            raise ValueError("--game/--size/--seed are valid only with --scope one")
        return [(game, size, seed) for game, size in ALL_CONDITIONS for seed in SEEDS]
    if args.game is None:
        raise ValueError("--scope one requires --game")
    size = 7 if args.game == "connect4" and args.size is None else args.size
    if args.game == "connect4" and size != 7:
        raise ValueError("Standard Connect Four uses --size 7")
    if args.game == "hex" and size not in (4, 6, 8):
        raise ValueError("Hex requires --size 4, 6 or 8")
    seeds = (args.seed,) if args.seed is not None else SEEDS
    return [(args.game, size, seed) for seed in seeds]


def _run_name(game, size, seed):
    variant = "7x6" if game == "connect4" else str(size)
    return f"{game}_{variant}_state_space_fixed_fixed-v4_placement-v1_seed{seed}"


def _environment(game, size, seed):
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith("AZ_") or name.startswith("CG_"):
            environment.pop(name, None)
    environment.update({
        "CG_GAME": game,
        "CG_SIZE": str(size),
        "CG_SEED": str(seed),
        "CG_NUM_ITERS": "200",
        "CG_ONLINE_EVAL": "off",
        "CG_4X4_EVERY_GEN_CHECKPOINTS": "on",
    })
    return environment


def main():
    args = _arguments()
    conditions = _conditions(args)
    base_dir = Path(__file__).resolve().parent
    experiments = base_dir / "experiments"
    missing = []
    print("Cross-game saturation evaluation plan:", flush=True)
    for index, (game, size, seed) in enumerate(conditions, start=1):
        run_dir = experiments / _run_name(game, size, seed)
        checkpoints = len(list(run_dir.glob("checkpoint_*.pth.tar")))
        state = "ready" if checkpoints else "missing"
        print(
            f"  [{index:02d}/{len(conditions)}] [{state}] {game} size={size} "
            f"seed={seed}: {checkpoints} checkpoints",
            flush=True,
        )
        if not checkpoints:
            missing.append(run_dir)
    if args.dry_run:
        return
    if missing:
        raise FileNotFoundError(
            "Selected training runs are incomplete:\n"
            + "\n".join(f"  {path}" for path in missing)
        )

    analyzer = base_dir / "analyze_crossgame_saturation.py"
    for index, (game, size, seed) in enumerate(conditions, start=1):
        print(
            f"===== [{index}/{len(conditions)}] Evaluating {game} size={size} "
            f"seed={seed} =====",
            flush=True,
        )
        subprocess.run(
            [sys.executable, "-B", str(analyzer)],
            cwd=base_dir,
            env=_environment(game, size, seed),
            check=True,
        )
    subprocess.run(
        [sys.executable, "-B", str(base_dir / "analyze_crossgame_summary.py")],
        cwd=base_dir,
        check=True,
    )
    print("All selected cross-game saturation evaluations completed.", flush=True)


if __name__ == "__main__":
    main()
