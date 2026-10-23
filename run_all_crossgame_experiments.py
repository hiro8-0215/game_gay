"""Run Connect Four/Hex fixed-v4 conditions sequentially with thermal safety."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

# The full batch is command-line configured. Ignore stale CG_* variables that
# may have been inherited from a previous individual VS Code launch.
_saved_crossgame_environment = {
    name: os.environ.pop(name)
    for name in tuple(os.environ)
    if name.startswith("CG_")
}
try:
    import crossgame_config as config
finally:
    os.environ.update(_saved_crossgame_environment)
from run_all_experiments import (
    _atomic_json,
    _attach_kill_on_close_job,
    _creation_flags,
    _log_tail,
    _monitor_child,
    _new_batch_dir,
    _tee_child_output,
)
from thermal_guard import GuardSettings, TemperatureGuard, ThermalTrip


SEEDS = tuple(config.SEEDS)


@dataclass(frozen=True)
class Condition:
    game: str
    size: int
    seed: int
    target_generation: int
    run_name: str
    entrypoint: str = "run_crossgame_experiment.py"

    @property
    def label(self) -> str:
        board = "7x6" if self.game == "connect4" else f"{self.size}x{self.size}"
        return f"{self.game} {board} seed{self.seed} -> Gen {self.target_generation}"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Connect Four 7x6 and Hex 4/6/8 under the same fixed-v4 "
            "numeric resource protocol, one child process at a time."
        )
    )
    parser.add_argument("--scope", choices=("all", "one"), default="all")
    parser.add_argument("--game", choices=("connect4", "hex"))
    parser.add_argument("--size", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--connect4-target", type=int, default=200)
    parser.add_argument("--hex-4-target", type=int, default=200)
    parser.add_argument("--hex-6-target", type=int, default=200)
    parser.add_argument("--hex-8-target", type=int, default=400)
    parser.add_argument("--online-eval", action="store_true")
    parser.add_argument("--gpu-stop-c", type=float, default=90.0)
    parser.add_argument("--gpu-critical-c", type=float, default=94.0)
    parser.add_argument("--cpu-stop-c", type=float, default=95.0)
    parser.add_argument("--cpu-critical-c", type=float, default=100.0)
    parser.add_argument("--sustained-seconds", type=float, default=30.0)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--minimum-free-gib", type=float, default=20.0)
    parser.add_argument("--graceful-stop-seconds", type=float, default=60.0)
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _validate(args: argparse.Namespace) -> None:
    targets = (
        args.connect4_target,
        args.hex_4_target,
        args.hex_6_target,
        args.hex_8_target,
    )
    if any(value <= 0 or value % config.EVAL_INTERVAL for value in targets):
        raise ValueError(
            f"All targets must be positive multiples of {config.EVAL_INTERVAL}"
        )
    if args.scope == "one":
        if args.game is None:
            raise ValueError("--scope one requires --game")
        if args.game == "connect4" and args.size not in (None, 7):
            raise ValueError("Standard Connect Four uses --size 7")
        if args.game == "hex" and args.size not in (4, 6, 8):
            raise ValueError("Hex requires --size 4, 6 or 8")
    elif args.game is not None or args.size is not None or args.seed is not None:
        raise ValueError("--game/--size/--seed are valid only with --scope one")
    if args.graceful_stop_seconds <= 0:
        raise ValueError("graceful-stop-seconds must be positive")


def _condition(game: str, size: int, seed: int, target: int) -> Condition:
    return Condition(
        game=game,
        size=size,
        seed=seed,
        target_generation=target,
        run_name=config.experiment_name(game=game, size=size, seed=seed),
    )


def _conditions(args: argparse.Namespace) -> list[Condition]:
    targets = {
        ("connect4", 7): args.connect4_target,
        ("hex", 4): args.hex_4_target,
        ("hex", 6): args.hex_6_target,
        ("hex", 8): args.hex_8_target,
    }
    if args.scope == "one":
        size = 7 if args.game == "connect4" else args.size
        seeds = (args.seed,) if args.seed is not None else SEEDS
        return [
            _condition(args.game, size, seed, targets[(args.game, size)])
            for seed in seeds
        ]
    return [
        _condition(game, size, seed, target)
        for (game, size), target in targets.items()
        for seed in SEEDS
    ]


def _current_generation(experiments_dir: Path, condition: Condition) -> int:
    run_dir = experiments_dir / condition.run_name
    if not (run_dir / "best.pth.tar").is_file():
        return 0
    latest = 0
    metrics_dir = run_dir / "metrics"
    if metrics_dir.is_dir():
        for path in metrics_dir.glob("iteration_*.json"):
            try:
                latest = max(latest, int(path.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                pass
    return latest


def _environment(condition: Condition, online_eval: bool) -> dict[str, str]:
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith("AZ_") or name.startswith("CG_"):
            environment.pop(name, None)
    environment.update({
        "CG_GAME": condition.game,
        "CG_SIZE": str(condition.size),
        "CG_SEED": str(condition.seed),
        "CG_NUM_ITERS": str(condition.target_generation),
        "CG_ONLINE_EVAL": "on" if online_eval else "off",
        "CG_4X4_EVERY_GEN_CHECKPOINTS": "on",
        "CG_BATCH_ALLOW_PAST_TARGET": "1",
    })
    return environment


def _preflight(base_dir: Path) -> None:
    commands = (
        [sys.executable, "setup_placement.py", "build_ext", "--inplace"],
        [sys.executable, "-B", "validate_crossgame_protocol.py"],
    )
    print("Running Connect Four/Hex pre-flight checks...", flush=True)
    for command in commands:
        subprocess.run(command, cwd=base_dir, check=True)


def main() -> int:
    args = _arguments()
    _validate(args)
    base_dir = Path(__file__).resolve().parent
    experiments_dir = base_dir / "experiments"
    conditions = _conditions(args)
    settings = GuardSettings(
        poll_seconds=args.poll_seconds,
        sustained_seconds=args.sustained_seconds,
        gpu_stop_c=args.gpu_stop_c,
        gpu_critical_c=args.gpu_critical_c,
        cpu_stop_c=args.cpu_stop_c,
        cpu_critical_c=args.cpu_critical_c,
        minimum_free_gib=args.minimum_free_gib,
    )
    settings.validate()
    preview_guard = TemperatureGuard(settings, experiments_dir)
    preview = preview_guard.sample(
        phase="preflight",
        condition=None,
        child_pid=None,
    )
    preview_guard.assert_ready(preview)

    print("Cross-game sequential schedule:", flush=True)
    for index, condition in enumerate(conditions, start=1):
        current = _current_generation(experiments_dir, condition)
        status = "skip" if current >= condition.target_generation else "run"
        print(
            f"  [{index:02d}/{len(conditions)}] {condition.label}; "
            f"current Gen {current} [{status}]",
            flush=True,
        )
    print(
        f"Safety guard: {preview_guard.summary(preview)}, "
        f"GPU stop {settings.gpu_stop_c:.0f}C/{settings.sustained_seconds:.0f}s",
        flush=True,
    )
    if args.dry_run:
        return 0
    if not args.skip_preflight:
        _preflight(base_dir)

    batch_dir = _new_batch_dir(experiments_dir)
    guard = TemperatureGuard(
        settings,
        experiments_dir,
        log_path=batch_dir / "temperature_samples.jsonl",
    )
    progress_path = batch_dir / "crossgame_progress.json"
    progress = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "python": sys.executable,
        "settings": asdict(settings),
        "conditions": [asdict(condition) for condition in conditions],
        "completed": [],
        "skipped": [],
        "active": None,
        "stop_reason": None,
    }
    _atomic_json(progress_path, progress)
    print(f"Batch log: {batch_dir}", flush=True)

    active_child = None
    active_job = None
    output_thread = None
    active_log = None
    try:
        for index, condition in enumerate(conditions, start=1):
            current = _current_generation(experiments_dir, condition)
            if current >= condition.target_generation:
                progress["skipped"].append(
                    {"condition": condition.label, "generation": current}
                )
                _atomic_json(progress_path, progress)
                continue
            print(f"[{index}/{len(conditions)}] Starting {condition.label}", flush=True)
            progress["active"] = condition.label
            _atomic_json(progress_path, progress)
            active_log = batch_dir / (
                f"crossgame_{index:02d}_{condition.game}_{condition.size}_"
                f"seed{condition.seed}.log"
            )
            active_child = subprocess.Popen(
                [sys.executable, "-B", str(base_dir / condition.entrypoint)],
                cwd=base_dir,
                env=_environment(condition, args.online_eval),
                creationflags=_creation_flags(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=False,
            )
            output_thread = threading.Thread(
                target=_tee_child_output,
                args=(active_child, active_log),
                daemon=True,
            )
            output_thread.start()
            active_job = _attach_kill_on_close_job(active_child)
            return_code = _monitor_child(
                active_child, guard, condition, args.graceful_stop_seconds
            )
            output_thread.join(timeout=10)
            output_thread = None
            if active_job is not None:
                active_job.close()
                active_job = None
            active_child = None
            if return_code != 0:
                tail = _log_tail(active_log)
                raise RuntimeError(
                    f"Child experiment exited with code {return_code}. Log: {active_log}\n"
                    + (f"--- child log tail ---\n{tail}" if tail else "")
                )
            completed = _current_generation(experiments_dir, condition)
            progress["completed"].append(
                {"condition": condition.label, "generation": completed}
            )
            progress["active"] = None
            _atomic_json(progress_path, progress)
            active_log = None

        progress["status"] = "completed"
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print("All selected cross-game conditions reached their targets.", flush=True)
        return 0
    except ThermalTrip as exc:
        progress["status"] = "safety_stopped"
        progress["stop_reason"] = str(exc)
        _atomic_json(progress_path, progress)
        print(f"SAFETY STOP: {exc}", flush=True)
        return 75
    except KeyboardInterrupt:
        progress["status"] = "interrupted"
        progress["stop_reason"] = "KeyboardInterrupt"
        _atomic_json(progress_path, progress)
        raise
    except Exception as exc:
        progress["status"] = "failed"
        progress["stop_reason"] = str(exc)
        progress["child_log"] = str(active_log) if active_log else None
        _atomic_json(progress_path, progress)
        raise
    finally:
        if output_thread is not None:
            output_thread.join(timeout=10)
        if active_job is not None:
            active_job.close()


if __name__ == "__main__":
    raise SystemExit(main())
