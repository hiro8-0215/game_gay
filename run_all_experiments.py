"""Run the complete Othello-to-Mancala schedule with a thermal guard."""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from ctypes import wintypes

from thermal_guard import GuardSettings, TemperatureGuard, ThermalTrip


SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Condition:
    game: str
    size: int
    seed: int
    target_generation: int
    run_name: str
    entrypoint: str

    @property
    def label(self) -> str:
        return (
            f"{self.game} {self.size}x{self.size} seed{self.seed} "
            f"-> Gen {self.target_generation}"
            if self.game == "othello"
            else (
                f"mancala Kalah({self.size},4) seed{self.seed} "
                f"-> Gen {self.target_generation}"
            )
        )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train every registered Othello condition and then Kalah(4,4) and "
            "Kalah(6,4), one process at a time, with temperature monitoring."
        )
    )
    parser.add_argument("--othello-4-target", type=int, default=20)
    parser.add_argument("--othello-6-target", type=int, default=150)
    parser.add_argument("--othello-8-target", type=int, default=400)
    parser.add_argument("--mancala-target", type=int, default=200)
    parser.add_argument(
        "--mancala-only",
        action="store_true",
        help="Run only Kalah(4,4) then Kalah(6,4) for one selected seed.",
    )
    parser.add_argument(
        "--mancala-seed",
        type=int,
        choices=SEEDS,
        help="Seed used with --mancala-only (42, 43 or 44).",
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


def _validate_targets(args: argparse.Namespace) -> None:
    for name in (
        "othello_4_target",
        "othello_6_target",
        "othello_8_target",
        "mancala_target",
    ):
        value = int(getattr(args, name))
        if value <= 0 or value % 5:
            raise ValueError(f"{name.replace('_', '-')} must be a positive multiple of 5")
    if args.mancala_target > 200:
        raise ValueError("mancala-target cannot exceed the pre-registered Gen 200 limit")
    if args.mancala_only and args.mancala_seed is None:
        raise ValueError("--mancala-only requires --mancala-seed")
    if not args.mancala_only and args.mancala_seed is not None:
        raise ValueError("--mancala-seed is valid only with --mancala-only")
    if args.graceful_stop_seconds <= 0:
        raise ValueError("graceful-stop-seconds must be positive")


def _conditions(args: argparse.Namespace) -> list[Condition]:
    conditions = []
    targets = {
        4: args.othello_4_target,
        6: args.othello_6_target,
        8: args.othello_8_target,
    }
    if not args.mancala_only:
        for size in (4, 6, 8):
            for seed in SEEDS:
                conditions.append(Condition(
                    game="othello",
                    size=size,
                    seed=seed,
                    target_generation=int(targets[size]),
                    run_name=(
                        f"othello_{size}_state_space_fixed_fixed-v4_perf-v1_seed{seed}"
                    ),
                    entrypoint="run_experiment.py",
                ))
    mancala_seeds = (args.mancala_seed,) if args.mancala_only else SEEDS
    for size in (4, 6):
        for seed in mancala_seeds:
            conditions.append(Condition(
                game="mancala",
                size=size,
                seed=seed,
                target_generation=int(args.mancala_target),
                run_name=(
                    f"mancala_{size}_external_validity_mancala-v1_"
                        f"native-mcts-v2_seed{seed}"
                ),
                entrypoint="run_mancala_experiment.py",
            ))
    return conditions


def _current_generation(experiments_dir: Path, condition: Condition) -> int:
    run_dir = experiments_dir / condition.run_name
    if not (run_dir / "best.pth.tar").is_file():
        return 0
    metrics_dir = run_dir / "metrics"
    latest = 0
    if metrics_dir.is_dir():
        for path in metrics_dir.glob("iteration_*.json"):
            try:
                latest = max(latest, int(path.stem.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
    return latest


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name,
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _child_environment(condition: Condition) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update({
        "AZ_GAME": condition.game,
        "AZ_SIZE": str(condition.size),
        "AZ_SEED": str(condition.seed),
        "AZ_NUM_ITERS": str(condition.target_generation),
        "AZ_ONLINE_EVAL": "off",
        "AZ_BATCH_ALLOW_PAST_TARGET": "1",
    })
    if condition.game == "othello":
        environment["AZ_4X4_EVERY_GEN_CHECKPOINTS"] = "on"
    return environment


def _run_preflight(base_dir: Path) -> None:
    common = os.environ.copy()
    common.update({
        "AZ_ONLINE_EVAL": "off",
        "AZ_4X4_EVERY_GEN_CHECKPOINTS": "on",
    })
    othello = common | {
        "AZ_GAME": "othello",
        "AZ_SIZE": "8",
        "AZ_SEED": "42",
        "AZ_NUM_ITERS": "400",
    }
    commands = (
        ([sys.executable, "-B", "validate_protocol.py"], othello),
        ([sys.executable, "setup_mancala.py", "build_ext", "--inplace"], common),
        ([sys.executable, "-B", "validate_all_mancala_protocols.py"], common),
    )
    print("Running Othello and Mancala pre-flight checks...", flush=True)
    for command, environment in commands:
        subprocess.run(command, cwd=base_dir, env=environment, check=True)


def _creation_flags() -> int:
    if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        return subprocess.CREATE_NEW_PROCESS_GROUP
    return 0


class _WindowsJob:
    """Kill a training child if the supervising batch process disappears."""

    def __init__(self, handle) -> None:
        self.handle = handle

    def close(self) -> None:
        if self.handle and os.name == "nt":
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(self.handle)
            self.handle = None


def _attach_kill_on_close_job(child: subprocess.Popen) -> _WindowsJob | None:
    if os.name != "nt":
        return None

    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        print(f"WARNING: CreateJobObject failed: {ctypes.WinError(ctypes.get_last_error())}")
        return None
    information = ExtendedLimitInformation()
    information.BasicLimitInformation.LimitFlags = 0x00002000
    configured = kernel32.SetInformationJobObject(
        job,
        9,
        ctypes.byref(information),
        ctypes.sizeof(information),
    )
    assigned = configured and kernel32.AssignProcessToJobObject(
        job,
        wintypes.HANDLE(int(child._handle)),
    )
    if not assigned:
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(job)
        print(f"WARNING: child-process safety job could not be attached: {error}")
        return None
    return _WindowsJob(job)


def _safe_stop(child: subprocess.Popen, timeout: float, reason: str) -> str:
    if child.poll() is not None:
        return "already_exited"
    print(f"Requesting graceful stop: {reason}", flush=True)
    try:
        if os.name == "nt" and hasattr(signal, "CTRL_BREAK_EVENT"):
            child.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            child.send_signal(signal.SIGINT)
        child.wait(timeout=timeout)
        return "graceful_interrupt"
    except (OSError, subprocess.TimeoutExpired):
        pass
    print("Graceful stop timed out; terminating the child process...", flush=True)
    child.terminate()
    try:
        child.wait(timeout=15)
        return "terminated"
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        return "killed"


def _monitor_child(
    child: subprocess.Popen,
    guard: TemperatureGuard,
    condition: Condition,
    graceful_timeout: float,
) -> int:
    guard.reset_sustained_state()
    last_summary = 0.0
    while child.poll() is None:
        record = guard.sample(
            phase="training",
            condition=condition.label,
            child_pid=child.pid,
        )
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


def _new_batch_dir(experiments_dir: Path) -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    candidate = experiments_dir / "batch_runs" / stamp
    suffix = 1
    while candidate.exists():
        candidate = experiments_dir / "batch_runs" / f"{stamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


_TQDM_PROGRESS = re.compile(
    r"^(Training Net|Self Play Positions):\s*(\d+)%\|.*?\|\s*(\d+/\d+)"
)


def _compact_progress(output: str) -> str | None:
    match = _TQDM_PROGRESS.match(output.strip("\r\n"))
    if match is None:
        return None
    label, percent, count = match.groups()
    return f"{label}: {percent}% {count}"


def _tee_child_output(child: subprocess.Popen, log_path: Path) -> None:
    """Mirror child stdout/stderr to the terminal and a durable batch log."""
    if child.stdout is None:
        return
    # Popen's text mode enables universal-newline translation.  That changes
    # tqdm's carriage-return refreshes ("\r") into newlines, so every progress
    # update is printed as a separate terminal row.  Decode the binary pipe
    # ourselves with newline="" to preserve carriage returns exactly.
    stream = io.TextIOWrapper(
        child.stdout,
        encoding="utf-8",
        errors="replace",
        newline="",
    )
    with stream, log_path.open(
        "w", encoding="utf-8", errors="replace", newline=""
    ) as handle:
        active_progress = False
        for output in stream:
            handle.write(output)
            handle.flush()
            compact = _compact_progress(output)
            if compact is not None:
                # The child sees a pipe and cannot measure VS Code's terminal
                # width. A full tqdm row may wrap before its carriage return,
                # making every refresh appear on a new line. Keep only a short
                # terminal status; preserve the full raw text in the log.
                columns = max(2, shutil.get_terminal_size(fallback=(64, 24)).columns)
                width = min(48, columns - 1)
                sys.stdout.write("\r" + compact[:width].ljust(width))
                if output.endswith("\n"):
                    sys.stdout.write("\n")
                    active_progress = False
                else:
                    sys.stdout.write("\r")
                    active_progress = True
            else:
                if active_progress and output.strip("\r\n"):
                    sys.stdout.write("\n")
                    active_progress = False
                sys.stdout.write(output)
                if "\n" in output:
                    active_progress = False
            sys.stdout.flush()


def _log_tail(path: Path | None, limit: int = 8_000) -> str:
    if path is None or not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-limit:]


def main() -> int:
    args = _arguments()
    _validate_targets(args)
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

    print("Complete sequential schedule:", flush=True)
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
        f"GPU stop {settings.gpu_stop_c:.0f}C/{settings.sustained_seconds:.0f}s, "
        f"critical {settings.gpu_critical_c:.0f}C",
        flush=True,
    )
    if not preview["cpu_sensors"]:
        print(
            "CPU Package sensor: unavailable; GPU is mandatory and the Windows "
            "ACPI thermal zone is monitored as a secondary sensor.",
            flush=True,
        )
    if args.dry_run:
        return 0

    if not args.skip_preflight:
        _run_preflight(base_dir)

    batch_dir = _new_batch_dir(experiments_dir)
    guard = TemperatureGuard(
        settings,
        experiments_dir,
        log_path=batch_dir / "temperature_samples.jsonl",
    )
    progress_path = batch_dir / "progress.json"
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
    active_output_thread = None
    active_log_path = None
    try:
        for index, condition in enumerate(conditions, start=1):
            current = _current_generation(experiments_dir, condition)
            if current >= condition.target_generation:
                print(f"[{index}/{len(conditions)}] Already complete: {condition.label}", flush=True)
                progress["skipped"].append({
                    "condition": condition.label,
                    "generation": current,
                })
                _atomic_json(progress_path, progress)
                continue

            print(f"[{index}/{len(conditions)}] Starting {condition.label}", flush=True)
            progress["active"] = condition.label
            _atomic_json(progress_path, progress)
            active_log_path = batch_dir / (
                f"condition_{index:02d}_{condition.game}_{condition.size}_"
                f"seed{condition.seed}.log"
            )
            active_child = subprocess.Popen(
                [sys.executable, "-B", str(base_dir / condition.entrypoint)],
                cwd=base_dir,
                env=_child_environment(condition),
                creationflags=_creation_flags(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=False,
            )
            active_output_thread = threading.Thread(
                target=_tee_child_output,
                args=(active_child, active_log_path),
                daemon=True,
            )
            active_output_thread.start()
            active_job = _attach_kill_on_close_job(active_child)
            return_code = _monitor_child(
                active_child,
                guard,
                condition,
                args.graceful_stop_seconds,
            )
            active_output_thread.join(timeout=10)
            active_output_thread = None
            if active_job is not None:
                active_job.close()
                active_job = None
            active_child = None
            if return_code != 0:
                tail = _log_tail(active_log_path)
                raise RuntimeError(
                    f"Child experiment exited with code {return_code}. "
                    f"Full child log: {active_log_path}\n"
                    + (f"--- child log tail ---\n{tail}" if tail else "")
                )
            active_log_path = None
            completed_generation = _current_generation(experiments_dir, condition)
            progress["completed"].append({
                "condition": condition.label,
                "generation": completed_generation,
            })
            progress["active"] = None
            _atomic_json(progress_path, progress)

        progress["status"] = "completed"
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print("All selected experiment conditions reached their targets.", flush=True)
        return 0
    except ThermalTrip as exc:
        if active_output_thread is not None:
            active_output_thread.join(timeout=10)
        if active_job is not None:
            active_job.close()
            active_job = None
        progress["status"] = "safety_stopped"
        progress["stop_reason"] = str(exc)
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print(f"SAFETY STOP: {exc}", flush=True)
        print("After cooling/inspection, run the same entry again to resume.", flush=True)
        return 75
    except KeyboardInterrupt:
        if active_child is not None and active_child.poll() is None:
            _safe_stop(active_child, args.graceful_stop_seconds, "user interrupt")
        if active_job is not None:
            active_job.close()
            active_job = None
        if active_output_thread is not None:
            active_output_thread.join(timeout=10)
        progress["status"] = "interrupted"
        progress["stop_reason"] = "user interrupt"
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        print("Batch interrupted; the same entry resumes from committed generations.", flush=True)
        return 130
    except Exception as exc:
        if active_child is not None and active_child.poll() is None:
            _safe_stop(active_child, args.graceful_stop_seconds, "batch error")
        if active_job is not None:
            active_job.close()
            active_job = None
        if active_output_thread is not None:
            active_output_thread.join(timeout=10)
        progress["status"] = "failed"
        progress["stop_reason"] = repr(exc)
        progress["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(progress_path, progress)
        raise


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        # Preserve a meaningful process exit code without raising SystemExit,
        # which VS Code's uncaught-exception breakpoint presents as a crash.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
