"""Complete a fixed-seed training/evaluation campaign.

The runner is intentionally conservative:

* one explicitly selected registered seed is used at a time;
* committed generations and completed fixed-anchor analyses are skipped;
* every condition is run in its own child process under the thermal guard;
* training and evaluation never overlap because the existing protocol lock is used;
* no checkpoint or archive is pruned automatically.

The default targets are the planned saturation-search limits rather than a
uniform Gen 500 limit.  A condition can be extended later without changing
the data already produced here.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from experiment_utils import ExperimentLock
from run_all_experiments import (
    _atomic_json,
    _attach_kill_on_close_job,
    _creation_flags,
    _log_tail,
    _new_batch_dir,
    _safe_stop,
    _tee_child_output,
)
from thermal_guard import GuardSettings, TemperatureGuard, ThermalTrip


REGISTERED_SEEDS = (42, 43, 44)
CONDITION_KEYS = (
    "othello-4",
    "othello-6",
    "othello-8",
    "mancala-4",
    "mancala-6",
    "connect4",
    "hex-4",
    "hex-6",
    "hex-8",
)
MINIMUM_TARGETS = {
    "othello_4_target": 50,
    "othello_6_target": 100,
    "othello_8_target": 350,
    "mancala_4_target": 50,
    "mancala_6_target": 100,
    "connect4_target": 150,
    "hex_4_target": 50,
    "hex_6_target": 150,
    # Hex 8 is not measured yet.  Start at 400 and extend by 50 only
    # when the fixed-anchor analysis has not confirmed saturation.
    "hex_8_target": 400,
}

# The current fixed-v4 / placement-v1 model snapshots are about 73 MiB.
# Use a slightly conservative constant plus a 2 MiB/generation allowance for
# compressed self-play archives and metrics.  This is only a planning estimate;
# the hard free-space guard remains authoritative while a campaign is running.
ESTIMATED_CHECKPOINT_MIB = 76.0
ESTIMATED_GENERATION_DATA_MIB = 2.0


@dataclass(frozen=True)
class Condition:
    family: str
    game: str
    size: int
    seed: int
    target_generation: int
    run_name: str
    train_entrypoint: str
    analysis_entrypoint: str
    analysis_step: int
    checkpoint_interval: int

    @property
    def board_label(self) -> str:
        if self.game == "connect4":
            return "7x6"
        if self.game == "mancala":
            return f"Kalah({self.size},4)"
        return f"{self.size}x{self.size}"

    @property
    def label(self) -> str:
        return (
            f"{self.game} {self.board_label} seed{self.seed} "
            f"-> Gen {self.target_generation}"
        )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resume one fixed seed through every condition, then run "
            "fixed-anchor evaluation."
        )
    )
    parser.add_argument("--seed", type=int, choices=REGISTERED_SEEDS, default=42)
    parser.add_argument(
        "--campaign-profile",
        choices=("custom", "minimum", "uniform-500"),
        default="custom",
        help=(
            "minimum: use observed minimum targets and extend by 50 until "
            "saturation is confirmed; uniform-500: seed42 only, Gen 500 for "
            "all nine conditions; custom: use the explicit target arguments."
        ),
    )
    parser.add_argument("--othello-4-target", type=int, default=20)
    parser.add_argument("--othello-6-target", type=int, default=150)
    parser.add_argument("--othello-8-target", type=int, default=400)
    parser.add_argument("--mancala-4-target", type=int, default=200)
    parser.add_argument("--mancala-6-target", type=int, default=140)
    parser.add_argument("--connect4-target", type=int, default=200)
    parser.add_argument("--hex-4-target", type=int, default=50)
    parser.add_argument("--hex-6-target", type=int, default=200)
    parser.add_argument("--hex-8-target", type=int, default=400)
    parser.add_argument(
        "--scope",
        choices=("all", "interim-report"),
        default="all",
        help=(
            "Condition set to run. 'interim-report' runs only Othello 8x8, "
            "Connect Four, Hex 4x4 and Hex 6x6, in that order."
        ),
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Train to each target but do not run fixed-anchor evaluation.",
    )
    parser.add_argument(
        "--exclude-condition",
        action="append",
        choices=CONDITION_KEYS,
        default=[],
        help=(
            "Exclude one condition from this campaign. May be specified "
            "multiple times; existing data is left untouched."
        ),
    )
    parser.add_argument(
        "--skip-hex4-fine-analysis",
        action="store_true",
        help=(
            "Skip the supplemental one-generation analysis for dense "
            "Othello/Hex 4x4 runs."
        ),
    )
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


def _apply_campaign_profile(args: argparse.Namespace) -> None:
    if args.campaign_profile == "minimum":
        for name, value in MINIMUM_TARGETS.items():
            setattr(args, name, value)
        args.scope = "all"
        if args.skip_evaluation:
            raise ValueError(
                "The minimum campaign requires evaluation so an unconfirmed "
                "condition can be extended safely"
            )
    elif args.campaign_profile == "uniform-500":
        if args.seed != 42:
            raise ValueError("uniform-500 is reserved for seed42")
        for name in MINIMUM_TARGETS:
            setattr(args, name, 500)
        args.scope = "all"
        args.skip_hex4_fine_analysis = True


def _validate_targets(args: argparse.Namespace) -> None:
    names = (
        "othello_4_target",
        "othello_6_target",
        "othello_8_target",
        "mancala_4_target",
        "mancala_6_target",
        "connect4_target",
        "hex_4_target",
        "hex_6_target",
        "hex_8_target",
    )
    for name in names:
        value = int(getattr(args, name))
        if value <= 0 or value % 5:
            raise ValueError(
                f"{name.replace('_', '-')} must be a positive multiple of 5"
            )
    mancala_extended = (
        args.campaign_profile == "uniform-500"
        and args.seed == 42
        and args.mancala_4_target == 500
        and args.mancala_6_target == 500
    )
    if (
        args.mancala_4_target > 200 or args.mancala_6_target > 200
    ) and not mancala_extended:
        raise ValueError(
            "Mancala can exceed the registered Gen 200 limit only in the "
            "audited seed42 uniform-500 extension"
        )
    if args.graceful_stop_seconds <= 0:
        raise ValueError("graceful-stop-seconds must be positive")


def _conditions(args: argparse.Namespace) -> list[Condition]:
    seed = int(args.seed)
    dense_minimum_4x4 = args.campaign_profile in {"custom", "minimum"}
    conditions = [
        Condition(
            "othello", "othello", 4, seed, args.othello_4_target,
            f"othello_4_state_space_fixed_fixed-v4_perf-v1_seed{seed}",
            "run_experiment.py", "analyze_latest_vs_history.py", 5,
            1 if dense_minimum_4x4 else 5,
        ),
        Condition(
            "othello", "othello", 6, seed, args.othello_6_target,
            f"othello_6_state_space_fixed_fixed-v4_perf-v1_seed{seed}",
            "run_experiment.py", "analyze_latest_vs_history.py", 5, 5,
        ),
        Condition(
            "othello", "othello", 8, seed, args.othello_8_target,
            f"othello_8_state_space_fixed_fixed-v4_perf-v1_seed{seed}",
            "run_experiment.py", "analyze_latest_vs_history.py", 5, 5,
        ),
        Condition(
            "mancala", "mancala", 4, seed, args.mancala_4_target,
            f"mancala_4_external_validity_mancala-v1_native-mcts-v2_seed{seed}",
            "run_mancala_experiment.py",
            "analyze_mancala_latest_vs_history.py", 5, 5,
        ),
        Condition(
            "mancala", "mancala", 6, seed, args.mancala_6_target,
            f"mancala_6_external_validity_mancala-v1_native-mcts-v2_seed{seed}",
            "run_mancala_experiment.py",
            "analyze_mancala_latest_vs_history.py", 5, 5,
        ),
        Condition(
            "crossgame", "connect4", 7, seed, args.connect4_target,
            f"connect4_7x6_state_space_fixed_fixed-v4_placement-v1_seed{seed}",
            "run_crossgame_experiment.py",
            "analyze_crossgame_latest_vs_history.py", 5, 5,
        ),
        Condition(
            "crossgame", "hex", 4, seed, args.hex_4_target,
            f"hex_4_state_space_fixed_fixed-v4_placement-v1_seed{seed}",
            "run_crossgame_experiment.py",
            "analyze_crossgame_latest_vs_history.py", 5,
            1 if dense_minimum_4x4 else 5,
        ),
        Condition(
            "crossgame", "hex", 6, seed, args.hex_6_target,
            f"hex_6_state_space_fixed_fixed-v4_placement-v1_seed{seed}",
            "run_crossgame_experiment.py",
            "analyze_crossgame_latest_vs_history.py", 5, 5,
        ),
        Condition(
            "crossgame", "hex", 8, seed, args.hex_8_target,
            f"hex_8_state_space_fixed_fixed-v4_placement-v1_seed{seed}",
            "run_crossgame_experiment.py",
            "analyze_crossgame_latest_vs_history.py", 5, 5,
        ),
    ]
    if args.scope == "interim-report":
        selected = {
            ("othello", 8),
            ("connect4", 7),
            ("hex", 4),
            ("hex", 6),
        }
        conditions = [
            condition
            for condition in conditions
            if (condition.game, condition.size) in selected
        ]
    excluded = set(args.exclude_condition)
    if excluded:
        def condition_key(condition: Condition) -> str:
            if condition.game == "connect4":
                return "connect4"
            return f"{condition.game}-{condition.size}"

        conditions = [
            condition
            for condition in conditions
            if condition_key(condition) not in excluded
        ]
    return conditions


def _current_generation(experiments_dir: Path, condition: Condition) -> int:
    run_dir = experiments_dir / condition.run_name
    metrics_jsonl = run_dir / "metrics.jsonl"
    if metrics_jsonl.is_file():
        latest = 0
        with metrics_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                latest = max(latest, int(json.loads(line)["iteration"]))
        if latest:
            return latest

    latest = 0
    metrics_dir = run_dir / "metrics"
    if metrics_dir.is_dir():
        for path in metrics_dir.glob("iteration_*.json"):
            try:
                latest = max(latest, int(path.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
    return latest


def _primary_analysis_path(experiments_dir: Path, condition: Condition) -> Path:
    return (
        experiments_dir
        / condition.run_name
        / "evaluations"
        / f"latest_vs_history_anchor_{condition.target_generation:06d}.json"
    )


def _analysis_complete(path: Path, condition: Condition, step: int) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        analysis = payload["analysis_config"]
        return bool(
            payload.get("complete")
            and int(analysis["anchor_generation"]) == condition.target_generation
            and int(analysis["step"]) == step
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _clean_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith("AZ_") or name.startswith("CG_"):
            environment.pop(name, None)
    return environment


def _manifest_checkpoint_interval(
    experiments_dir: Path, condition: Condition
) -> int | None:
    manifest_path = experiments_dir / condition.run_name / "run_config.json"
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return int(payload["protocol"]["checkpoint_interval"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _condition_environment(
    condition: Condition,
    experiments_dir: Path,
    *,
    phase: str,
) -> dict[str, str]:
    environment = _clean_environment()
    manifest_interval = _manifest_checkpoint_interval(experiments_dir, condition)
    # Existing 4x4 dense runs must present their original manifest value while
    # validating.  A dedicated training wrapper switches only future numbered
    # snapshot persistence to the common five-generation grid afterwards.
    dense_4x4 = (
        manifest_interval == 1
        if manifest_interval is not None
        else condition.checkpoint_interval == 1
    )
    requested_iterations = condition.target_generation
    if phase == "evaluation" and condition.game == "mancala":
        # The fixed-anchor analyzer does not use NUM_ITERS to select its anchor.
        # Keep the immutable Mancala-v1 protocol declaration at its original
        # Gen-200 registration while evaluating a post-hoc Gen-500 extension.
        requested_iterations = min(requested_iterations, 200)
    if condition.family in {"othello", "mancala"}:
        environment.update({
            "AZ_GAME": condition.game,
            "AZ_SIZE": str(condition.size),
            "AZ_SEED": str(condition.seed),
            "AZ_NUM_ITERS": str(requested_iterations),
            "AZ_ONLINE_EVAL": "off",
            "AZ_4X4_EVERY_GEN_CHECKPOINTS": "on" if dense_4x4 else "off",
            "AZ_BATCH_ALLOW_PAST_TARGET": "1",
        })
    else:
        environment.update({
            "CG_GAME": condition.game,
            "CG_SIZE": str(condition.size),
            "CG_SEED": str(condition.seed),
            "CG_NUM_ITERS": str(requested_iterations),
            "CG_ONLINE_EVAL": "off",
            "CG_4X4_EVERY_GEN_CHECKPOINTS": "on" if dense_4x4 else "off",
            "CG_BATCH_ALLOW_PAST_TARGET": "1",
        })
    return environment


def _training_entrypoint(
    experiments_dir: Path, condition: Condition
) -> str:
    if condition.game == "mancala" and condition.target_generation > 200:
        return "run_mancala_uniform_extension.py"
    if (
        condition.checkpoint_interval == 5
        and condition.size == 4
        and _manifest_checkpoint_interval(
            experiments_dir, condition
        ) == 1
    ):
        if condition.family == "othello":
            return "run_othello_sparse_resume.py"
        if condition.family == "crossgame" and condition.game == "hex":
            return "run_crossgame_sparse_resume.py"
    return condition.train_entrypoint


def _preflight(base_dir: Path, families: set[str], seed: int) -> None:
    commands: list[tuple[list[str], dict[str, str]]] = []
    if "othello" in families:
        environment = _clean_environment()
        environment.update({
            "AZ_GAME": "othello",
            "AZ_SIZE": "8",
            "AZ_SEED": str(seed),
            "AZ_NUM_ITERS": "400",
            "AZ_ONLINE_EVAL": "off",
            "AZ_4X4_EVERY_GEN_CHECKPOINTS": "off",
        })
        commands.append(([sys.executable, "-B", "validate_protocol.py"], environment))
    if "mancala" in families:
        environment = _clean_environment()
        environment.update({
            "AZ_GAME": "mancala",
            "AZ_SIZE": "4",
            "AZ_SEED": str(seed),
            "AZ_NUM_ITERS": "200",
            "AZ_ONLINE_EVAL": "off",
        })
        commands.append((
            [sys.executable, "-B", "validate_all_mancala_protocols.py"],
            environment,
        ))
    if "crossgame" in families:
        environment = _clean_environment()
        environment.update({
            "CG_GAME": "hex",
            "CG_SIZE": "4",
            "CG_SEED": str(seed),
            "CG_NUM_ITERS": "50",
            "CG_ONLINE_EVAL": "off",
            "CG_4X4_EVERY_GEN_CHECKPOINTS": "off",
        })
        commands.append((
            [sys.executable, "-B", "validate_crossgame_protocol.py"],
            environment,
        ))

    for command, environment in commands:
        print(f"Preflight: {' '.join(command[2:])}", flush=True)
        subprocess.run(command, cwd=base_dir, env=environment, check=True)


def _monitor_child(
    child: subprocess.Popen,
    guard: TemperatureGuard,
    *,
    phase: str,
    label: str,
    graceful_timeout: float,
) -> int:
    guard.reset_sustained_state()
    last_summary = 0.0
    while child.poll() is None:
        record = guard.sample(phase=phase, condition=label, child_pid=child.pid)
        now = time.monotonic()
        if now - last_summary >= 60.0:
            print(f"[safety] {guard.summary(record)}", flush=True)
            last_summary = now
        reason = guard.evaluate(record, now=now)
        if reason:
            stop_method = _safe_stop(child, graceful_timeout, reason)
            raise ThermalTrip(f"{reason}; stop_method={stop_method}")
        try:
            return child.wait(timeout=guard.settings.poll_seconds)
        except subprocess.TimeoutExpired:
            continue
    return int(child.returncode)


def _run_child(
    *,
    command: list[str],
    environment: dict[str, str],
    base_dir: Path,
    guard: TemperatureGuard,
    phase: str,
    label: str,
    log_path: Path,
    graceful_timeout: float,
) -> None:
    child = subprocess.Popen(
        command,
        cwd=base_dir,
        env=environment,
        creationflags=_creation_flags(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=False,
    )
    output_thread = threading.Thread(
        target=_tee_child_output,
        args=(child, log_path),
        daemon=True,
    )
    output_thread.start()
    job = _attach_kill_on_close_job(child)
    try:
        return_code = _monitor_child(
            child,
            guard,
            phase=phase,
            label=label,
            graceful_timeout=graceful_timeout,
        )
    except BaseException:
        if child.poll() is None:
            _safe_stop(child, graceful_timeout, f"{phase} supervisor stopped")
        raise
    finally:
        output_thread.join(timeout=10)
        if job is not None:
            job.close()

    if return_code != 0:
        tail = _log_tail(log_path)
        raise RuntimeError(
            f"{phase} child exited with code {return_code}. Log: {log_path}\n"
            + (f"--- child log tail ---\n{tail}" if tail else "")
        )


def _run_primary_analysis(
    condition: Condition,
    *,
    base_dir: Path,
    experiments_dir: Path,
    guard: TemperatureGuard,
    batch_dir: Path,
    index: int,
    graceful_timeout: float,
) -> None:
    path = _primary_analysis_path(experiments_dir, condition)
    if _analysis_complete(path, condition, condition.analysis_step):
        print(f"  evaluation already complete: {path.name}", flush=True)
        return

    run_dir = experiments_dir / condition.run_name
    checkpoint = run_dir / f"checkpoint_{condition.target_generation}.pth.tar"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Required anchor checkpoint is missing: {checkpoint}")

    log_path = batch_dir / (
        f"{index:02d}_{condition.game}_{condition.size}_seed{condition.seed}_"
        f"g{condition.target_generation}_evaluation.log"
    )
    command = [
        sys.executable,
        "-B",
        str(base_dir / condition.analysis_entrypoint),
        "--anchor-generation",
        str(condition.target_generation),
        "--step",
        str(condition.analysis_step),
    ]
    _run_child(
        command=command,
        environment=_condition_environment(
            condition, experiments_dir, phase="evaluation"
        ),
        base_dir=base_dir,
        guard=guard,
        phase="evaluation",
        label=condition.label,
        log_path=log_path,
        graceful_timeout=graceful_timeout,
    )
    if not _analysis_complete(path, condition, condition.analysis_step):
        raise RuntimeError(f"Evaluation did not commit a complete result: {path}")


def _run_dense4_fine_analysis(
    condition: Condition,
    *,
    base_dir: Path,
    experiments_dir: Path,
    guard: TemperatureGuard,
    batch_dir: Path,
    index: int,
    graceful_timeout: float,
) -> str:
    primary_path = _primary_analysis_path(experiments_dir, condition)
    payload = json.loads(primary_path.read_text(encoding="utf-8"))
    onset = payload.get("anchor_equivalence_onset_generation")
    confirmation = payload.get("anchor_equivalence_confirmation_generation")
    if onset is None:
        print(
            f"  {condition.game} 4x4 primary grid has no confirmed onset "
            "candidate; "
            "fine analysis skipped.",
            flush=True,
        )
        return "no_primary_onset"

    start = max(0, int(onset) - 5)
    end = min(
        condition.target_generation,
        int(confirmation if confirmation is not None else onset) + 5,
    )
    tag = f"fine_step1_g{start:03d}_g{end:03d}"
    fine_path = (
        experiments_dir
        / condition.run_name
        / "evaluations"
        / f"latest_vs_history_anchor_{condition.target_generation:06d}_{tag}.json"
    )
    if _analysis_complete(fine_path, condition, 1):
        print(
            f"  {condition.game} 4x4 fine analysis already complete: "
            f"{fine_path.name}",
            flush=True,
        )
        return "already_complete"

    log_path = batch_dir / (
        f"{index:02d}_{condition.game}_4_seed{condition.seed}_"
        "fine_step1_evaluation.log"
    )
    command = [
        sys.executable,
        "-B",
        str(base_dir / condition.analysis_entrypoint),
        "--anchor-generation",
        str(condition.target_generation),
        "--step",
        "1",
        "--start-generation",
        str(start),
        "--end-generation",
        str(end),
        "--analysis-tag",
        tag,
    ]
    _run_child(
        command=command,
        environment=_condition_environment(
            condition, experiments_dir, phase="evaluation"
        ),
        base_dir=base_dir,
        guard=guard,
        phase="evaluation",
        label=f"{condition.label} fine Gen {start}-{end}",
        log_path=log_path,
        graceful_timeout=graceful_timeout,
    )
    if not _analysis_complete(fine_path, condition, 1):
        raise RuntimeError(f"Fine analysis did not commit a complete result: {fine_path}")
    return f"complete_g{start}_g{end}"


def _schedule_state(
    experiments_dir: Path,
    condition: Condition,
    skip_evaluation: bool,
) -> tuple[int, bool]:
    current = _current_generation(experiments_dir, condition)
    evaluation_complete = skip_evaluation or _analysis_complete(
        _primary_analysis_path(experiments_dir, condition),
        condition,
        condition.analysis_step,
    )
    return current, evaluation_complete


def _estimated_additional_storage_gib(
    experiments_dir: Path, conditions: list[Condition]
) -> float:
    estimated_mib = 0.0
    for condition in conditions:
        current = _current_generation(experiments_dir, condition)
        remaining = max(0, condition.target_generation - current)
        if not remaining:
            continue

        step = condition.checkpoint_interval
        snapshots = (
            condition.target_generation // step - current // step
        )
        if current == 0:
            # A newly created run also commits checkpoint_0 and best.pth.tar.
            snapshots += 2
        estimated_mib += snapshots * ESTIMATED_CHECKPOINT_MIB
        estimated_mib += remaining * ESTIMATED_GENERATION_DATA_MIB
    return estimated_mib / 1024.0


def _confirmed_saturation(
    experiments_dir: Path, condition: Condition
) -> tuple[bool, int | None, int | None]:
    path = _primary_analysis_path(experiments_dir, condition)
    if not _analysis_complete(path, condition, condition.analysis_step):
        return False, None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    onset = payload.get("anchor_equivalence_onset_generation")
    confirmation = payload.get("anchor_equivalence_confirmation_generation")
    return onset is not None and confirmation is not None, onset, confirmation


def main() -> int:
    args = _arguments()
    _apply_campaign_profile(args)
    _validate_targets(args)
    base_dir = Path(__file__).resolve().parent
    experiments_dir = base_dir / "experiments"
    conditions = _conditions(args)
    condition_count = len(conditions)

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

    print(
        f"Fixed-seed campaign (seed={args.seed}, profile={args.campaign_profile}, "
        f"scope={args.scope}, formal_analysis_step=5):",
        flush=True,
    )
    if args.exclude_condition:
        print(
            "  Excluded conditions: "
            + ", ".join(sorted(set(args.exclude_condition))),
            flush=True,
        )
    pending_families: set[str] = set()
    for index, condition in enumerate(conditions, start=1):
        current, evaluation_complete = _schedule_state(
            experiments_dir, condition, args.skip_evaluation
        )
        train_status = "complete" if current >= condition.target_generation else "run"
        eval_status = "complete" if evaluation_complete else "run"
        if train_status == "run" or eval_status == "run":
            pending_families.add(condition.family)
        print(
            f"  [{index}/{condition_count}] {condition.label}; current Gen {current}; "
            f"checkpoint_step={condition.checkpoint_interval}, "
            f"training={train_status}, evaluation={eval_status}",
            flush=True,
        )

    estimated_gib = _estimated_additional_storage_gib(
        experiments_dir, conditions
    )
    free_gib = shutil.disk_usage(experiments_dir).free / (1024 ** 3)
    projected_free_gib = free_gib - estimated_gib
    print(
        f"Initial-target storage estimate: +{estimated_gib:.1f} GiB; "
        f"current free {free_gib:.1f} GiB; projected free "
        f"{projected_free_gib:.1f} GiB (runtime floor "
        f"{args.minimum_free_gib:.1f} GiB)",
        flush=True,
    )
    if args.campaign_profile == "minimum":
        print(
            "  Minimum profile may need additional 50-generation extensions "
            "when saturation is not yet confirmed.",
            flush=True,
        )
    if projected_free_gib < args.minimum_free_gib:
        print(
            "  WARNING: the initial targets are unlikely to finish while "
            "preserving the configured free-space reserve. Free more space "
            "before the campaign; the guard will stop safely at the floor.",
            flush=True,
        )

    if not pending_families:
        print("All selected targets and evaluations are already complete.", flush=True)
        return 0
    if args.dry_run:
        print(
            "[DRY RUN] Plan display only; no training or evaluation was started.",
            flush=True,
        )
        return 0

    # Give a clear error before preflight if another training/evaluation process
    # (for example the currently running Hex 4x4 job) still owns the lock.
    try:
        with ExperimentLock(experiments_dir / ".fixed_protocol_training.lock"):
            pass
    except RuntimeError as exc:
        raise RuntimeError(
            "A fixed-protocol training/evaluation is already running. Stop it "
            "cleanly or wait for it to finish, then launch this schedule."
        ) from exc

    preview_guard = TemperatureGuard(settings, experiments_dir)
    preview = preview_guard.sample(
        phase="preflight",
        condition=f"seed{args.seed} {args.campaign_profile} campaign",
        child_pid=None,
    )
    preview_guard.assert_ready(preview)
    print(f"Safety guard: {preview_guard.summary(preview)}", flush=True)

    if not args.skip_preflight:
        _preflight(base_dir, pending_families, args.seed)

    batch_dir = _new_batch_dir(experiments_dir)
    guard = TemperatureGuard(
        settings,
        experiments_dir,
        log_path=batch_dir / f"seed{args.seed}_temperature_samples.jsonl",
    )
    progress_path = batch_dir / f"seed{args.seed}_campaign_progress.json"
    progress = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "python": sys.executable,
        "seed": args.seed,
        "campaign_profile": args.campaign_profile,
        "checkpoint_interval": "recorded_per_condition",
        "scope": args.scope,
        "excluded_conditions": sorted(set(args.exclude_condition)),
        "settings": asdict(settings),
        "conditions": [asdict(condition) for condition in conditions],
        "events": [],
        "active": None,
        "stop_reason": None,
    }
    _atomic_json(progress_path, progress)
    print(f"Batch log: {batch_dir}", flush=True)

    try:
        campaign_queue = list(enumerate(conditions, start=1))
        queue_position = 0
        while queue_position < len(campaign_queue):
            index, condition = campaign_queue[queue_position]
            queue_position += 1
            current = _current_generation(experiments_dir, condition)
            if current < condition.target_generation:
                progress["active"] = {
                    "phase": "training",
                    "condition": condition.label,
                }
                _atomic_json(progress_path, progress)
                print(
                    f"[{index}/{condition_count}] Training {condition.label}; "
                    f"resume Gen {current}",
                    flush=True,
                )
                train_log = batch_dir / (
                    f"{index:02d}_{condition.game}_{condition.size}_seed{condition.seed}_"
                    f"g{condition.target_generation}_training.log"
                )
                _run_child(
                    command=[
                        sys.executable,
                        "-B",
                        str(base_dir / _training_entrypoint(experiments_dir, condition)),
                    ],
                    environment=_condition_environment(
                        condition, experiments_dir, phase="training"
                    ),
                    base_dir=base_dir,
                    guard=guard,
                    phase="training",
                    label=condition.label,
                    log_path=train_log,
                    graceful_timeout=args.graceful_stop_seconds,
                )
                current = _current_generation(experiments_dir, condition)
                if current < condition.target_generation:
                    raise RuntimeError(
                        f"Training ended at Gen {current}, below target "
                        f"Gen {condition.target_generation}: {condition.label}"
                    )
                progress["events"].append({
                    "phase": "training",
                    "condition": condition.label,
                    "result": "completed",
                    "generation": current,
                })
                _atomic_json(progress_path, progress)
            else:
                print(
                    f"[{index}/{condition_count}] Training already complete: {condition.label} "
                    f"(Gen {current})",
                    flush=True,
                )

            if args.skip_evaluation:
                continue

            if _analysis_complete(
                _primary_analysis_path(experiments_dir, condition),
                condition,
                condition.analysis_step,
            ):
                print(f"  primary evaluation already complete", flush=True)
            else:
                progress["active"] = {
                    "phase": "evaluation",
                    "condition": condition.label,
                }
                _atomic_json(progress_path, progress)
                print(f"  evaluating fixed anchor Gen {condition.target_generation}", flush=True)
                _run_primary_analysis(
                    condition,
                    base_dir=base_dir,
                    experiments_dir=experiments_dir,
                    guard=guard,
                    batch_dir=batch_dir,
                    index=index,
                    graceful_timeout=args.graceful_stop_seconds,
                )
                progress["events"].append({
                    "phase": "evaluation",
                    "condition": condition.label,
                    "result": "completed",
                    "anchor_generation": condition.target_generation,
                    "step": condition.analysis_step,
                })
                _atomic_json(progress_path, progress)

            if (
                condition.game in {"othello", "hex"}
                and condition.size == 4
                and condition.checkpoint_interval == 1
                and not args.skip_hex4_fine_analysis
            ):
                progress["active"] = {
                    "phase": "fine_evaluation",
                    "condition": condition.label,
                }
                _atomic_json(progress_path, progress)
                fine_result = _run_dense4_fine_analysis(
                    condition,
                    base_dir=base_dir,
                    experiments_dir=experiments_dir,
                    guard=guard,
                    batch_dir=batch_dir,
                    index=index,
                    graceful_timeout=args.graceful_stop_seconds,
                )
                progress["events"].append({
                    "phase": "fine_evaluation",
                    "condition": condition.label,
                    "result": fine_result,
                })
                _atomic_json(progress_path, progress)

            progress["active"] = None
            _atomic_json(progress_path, progress)

            if args.campaign_profile == "minimum":
                confirmed, onset, confirmation = _confirmed_saturation(
                    experiments_dir, condition
                )
                if confirmed:
                    print(
                        f"  saturation confirmed: onset Gen {onset}, "
                        f"confirmation Gen {confirmation}",
                        flush=True,
                    )
                elif condition.target_generation < 500:
                    extended_target = min(500, condition.target_generation + 50)
                    extended = replace(
                        condition, target_generation=extended_target
                    )
                    print(
                        f"  saturation not confirmed at Gen "
                        f"{condition.target_generation}; scheduling extension "
                        f"to Gen {extended_target}",
                        flush=True,
                    )
                    progress["events"].append({
                        "phase": "adaptive_extension",
                        "condition": condition.label,
                        "result": "scheduled",
                        "next_target_generation": extended_target,
                    })
                    _atomic_json(progress_path, progress)
                    campaign_queue.append((index, extended))
                else:
                    raise RuntimeError(
                        f"Saturation was not confirmed by the maximum Gen 500: "
                        f"{condition.label}"
                    )

        progress["status"] = "completed"
        progress["active"] = None
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print("All fixed-seed campaign targets and evaluations are complete.", flush=True)
        return 0
    except ThermalTrip as exc:
        progress["status"] = "safety_stopped"
        progress["stop_reason"] = str(exc)
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print(f"SAFETY STOP: {exc}", flush=True)
        print("After cooling, launch the same entry to resume.", flush=True)
        return 75
    except KeyboardInterrupt:
        progress["status"] = "interrupted"
        progress["stop_reason"] = "user interrupt"
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print("Interrupted. Launch the same entry to resume committed work.", flush=True)
        return 130
    except Exception as exc:
        progress["status"] = "failed"
        progress["stop_reason"] = repr(exc)
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        raise


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
