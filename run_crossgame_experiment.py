"""Run one Connect Four or Hex fixed-v4 condition."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import coloredlogs
except ImportError:
    coloredlogs = None

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

import crossgame_config as config
from crossgame_coach import Coach
from crossgame_nnet import NNetWrapper
from crossgame_saturator import SaturationDetector
from experiment_utils import ExperimentLock, atomic_json_dump, seed_everything
from utils import dotdict


log = logging.getLogger(__name__)
if coloredlogs is not None:
    coloredlogs.install(level="INFO")
else:
    logging.basicConfig(level=logging.INFO)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _game():
    if config.GAME == "connect4":
        from connect4.FixedConnect4Game import FixedConnect4Game

        return FixedConnect4Game()
    from hex.HexGame import HexGame

    return HexGame(config.SIZE)


def _source_files():
    shared = [
        "config.py",
        "Coach.py",
        "Game.py",
        "NeuralNet.py",
        "replay_buffer.py",
        "saturator.py",
        "experiment_utils.py",
        "utils.py",
    ]
    crossgame = [
        "crossgame_config.py",
        "crossgame_coach.py",
        "crossgame_evaluation.py",
        "crossgame_nnet.py",
        "checkpoint_io.py",
        "crossgame_saturator.py",
        "run_crossgame_experiment.py",
        "placement_mcts.cpp",
        "setup_placement.py",
    ]
    game_files = (
        ["connect4/FixedConnect4Game.py"]
        if config.GAME == "connect4"
        else ["hex/HexGame.py"]
    )
    return shared + crossgame + game_files


def _native_info(base_dir):
    try:
        import fast_placement
    except ImportError as exc:
        raise RuntimeError(
            "fast_placement is required; run: python setup_placement.py "
            "build_ext --inplace"
        ) from exc
    native_path = Path(fast_placement.__file__).resolve()
    source_hash = _sha256(base_dir / "placement_mcts.cpp")
    embedded_hash = getattr(fast_placement, "source_sha256", None)
    if embedded_hash != source_hash:
        raise RuntimeError(
            "fast_placement is stale relative to placement_mcts.cpp; rebuild it"
        )
    return {
        "name": native_path.name,
        "sha256": _sha256(native_path),
        "embedded_source_sha256": embedded_hash,
        "openmp_enabled": bool(getattr(fast_placement, "openmp_enabled", False)),
        "openmp_max_threads": int(getattr(fast_placement, "openmp_max_threads", 1)),
    }


def _write_or_validate_manifest(checkpoint_dir, base_dir):
    manifest_path = checkpoint_dir / "run_config.json"
    native = _native_info(base_dir)
    manifest = {
        "protocol": config.protocol_dict(),
        "iteration_limit_at_creation": config.NUM_ITERS,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "cpu": {
            "processor": platform.processor(),
            "machine": platform.machine(),
            "logical_count": os.cpu_count(),
        },
        "threading": {
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "openmp_enabled": native["openmp_enabled"],
            "openmp_max_threads": native["openmp_max_threads"],
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "source_hashes": {
            relative: _sha256(base_dir / relative)
            for relative in _source_files()
        },
        "native_module": native,
        "performance_implementation": {
            "version": config.IMPLEMENTATION_VERSION,
            "contiguous_replay_ring": True,
            "replay_device_snapshot_per_training_phase": True,
            "gpu_valid_symmetry_index_gather": True,
            "loss_sync_once_per_training_phase": True,
            "native_parallel_selfplay": True,
            "native_parallel_evaluation": True,
        },
    }
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        # Permit only this audited persistence-only upgrade. Other source or
        # protocol changes still require the usual immutable-field checks.
        old_hashes = existing.get("source_hashes", {})
        new_hashes = manifest["source_hashes"]
        changed = {
            name for name in set(old_hashes) | set(new_hashes)
            if old_hashes.get(name) != new_hashes.get(name)
        }
        persistence_upgrade = (
            changed == {"crossgame_nnet.py", "run_crossgame_experiment.py", "checkpoint_io.py"}
            and old_hashes.get("crossgame_nnet.py") == "7c3a482c6f54319fa72021437894f6930d4875e14f8cf0ecd2a976946fd6178b"
            and old_hashes.get("run_crossgame_experiment.py") == "7451ce09aa1afd1de2fd039a78ca4e8275609b50f24d346aee38a2ff33ecca62"
            and "checkpoint_io.py" not in old_hashes
            and all(existing.get(key) == manifest.get(key) for key in (
                "protocol", "native_module", "performance_implementation"
            ))
        )
        if persistence_upgrade:
            existing.setdefault("persistence_upgrades", []).append({
                "at_utc": datetime.now(timezone.utc).isoformat(),
                "reason": "fsync_and_crc_validation_with_previous_full_restart_backup",
                "previous_source_hashes": dict(old_hashes),
            })
            existing["source_hashes"] = new_hashes
            atomic_json_dump(manifest_path, existing)
            log.info("Recorded persistence-only upgrade; learning protocol unchanged")
        invariant = (
            "protocol", "source_hashes", "native_module", "performance_implementation"
        )
        mismatches = [key for key in invariant if existing.get(key) != manifest.get(key)]
        if mismatches and not config.ALLOW_CONFIG_MISMATCH:
            raise ValueError(
                "Existing run_config.json differs in immutable fields: "
                + ", ".join(mismatches)
            )
    else:
        atomic_json_dump(manifest_path, manifest)


def _record_execution_limit(checkpoint_dir, latest_generation):
    path = checkpoint_dir / "execution_limits.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "schema_version": 1,
            "policy": "requested_stop_generation_only; learning_schedule_is_absolute",
            "requests": [],
        }
    payload["requests"].append({
        "requested_stop_generation": config.NUM_ITERS,
        "resumed_from_generation": latest_generation,
        "online_evaluation": config.ONLINE_EVALUATION,
        "checkpoint_interval": config.checkpoint_interval(),
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    atomic_json_dump(path, payload)


def _run_locked(base_dir):
    seed_everything(config.SEED)
    checkpoint_dir = base_dir / "experiments" / config.experiment_name()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _write_or_validate_manifest(checkpoint_dir, base_dir)

    args = dotdict({
        "numIters": config.NUM_ITERS,
        "selfPlayPositions": config.SELF_PLAY_POSITIONS,
        "tempThreshold": config.temperature_threshold(),
        "maxlenOfQueue": config.MAXLEN_QUEUE,
        "cpuct_base": config.CPUCT_BASE,
        "cpuct_init": config.CPUCT_INIT,
        "dirichletTotalConcentration": config.DIRICHLET_TOTAL_CONCENTRATION,
        "dirichletEpsilon": config.DIRICHLET_EPSILON,
        "checkpoint": str(checkpoint_dir),
        "numMCTSSims": config.NUM_MCTS_SIMS,
    })
    game = _game()
    network = NNetWrapper(game)
    restart = checkpoint_dir / "best.pth.tar"
    latest_generation = 0
    if restart.exists():
        saved = network.load_checkpoint(str(checkpoint_dir), restart.name)
        latest_generation = int(saved.get("iteration") or 0)
        if latest_generation <= 0:
            raise ValueError("best.pth.tar does not contain a valid restart generation")
        log.info("Auto-resuming fixed protocol from generation %s", latest_generation)

    allow_past_target = os.environ.get("CG_BATCH_ALLOW_PAST_TARGET") == "1"
    if config.NUM_ITERS < latest_generation and not allow_past_target:
        raise ValueError(
            f"Requested generation {config.NUM_ITERS} is behind existing generation "
            f"{latest_generation}"
        )
    _record_execution_limit(checkpoint_dir, latest_generation)
    log.info(
        "Starting %s; stop generation %s (current %s)",
        config.experiment_name(), config.NUM_ITERS, latest_generation,
    )

    evaluator = None
    if config.ONLINE_EVALUATION:
        evaluator = SaturationDetector(
            game=game,
            eval_interval=config.EVAL_INTERVAL,
            compare_gap=config.COMPARE_GAP,
            consecutive_count=config.SATURATION_CONSECUTIVE,
            num_eval_games=config.NUM_EVAL_GAMES,
            lower_bound=config.SATURATION_LOWER,
            upper_bound=config.SATURATION_UPPER,
            confidence_z=config.CONFIDENCE_Z,
            results_path=checkpoint_dir / "evaluations" / "saturation.json",
            plot_path=checkpoint_dir / "saturation_curve.png",
        )

    if config.NUM_ITERS <= latest_generation:
        log.info("Condition already reached the requested generation; no training needed")
        return

    coach = Coach(game, network, args, evaluator=evaluator)
    if latest_generation:
        coach.loadReplayBuffer(latest_generation)
    coach.learn(start_iter=latest_generation + 1)


def main():
    base_dir = Path(__file__).resolve().parent
    experiments = base_dir / "experiments"
    experiments.mkdir(parents=True, exist_ok=True)
    with ExperimentLock(experiments / ".fixed_protocol_training.lock"):
        _run_locked(base_dir)


if __name__ == "__main__":
    main()
