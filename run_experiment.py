"""Entry point for one fixed-protocol, one-seed experiment run."""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import platform
import re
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

import config
from Coach import Coach
from experiment_utils import ExperimentLock, atomic_json_dump, seed_everything
from saturator import SaturationDetector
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


def _write_or_validate_manifest(checkpoint_dir, base_dir):
    manifest_path = checkpoint_dir / "run_config.json"
    native_modules = sorted(base_dir.glob("fast_mcts*.pyd")) if config.GAME == "othello" else []
    common_sources = [
        "config.py",
        "Coach.py",
        "MCTS.py",
        "Game.py",
        "NeuralNet.py",
        "replay_buffer.py",
        "utils.py",
        "evaluation.py",
        "saturator.py",
        "experiment_utils.py",
        "run_experiment.py",
        "setup.py",
        "requirements.txt",
    ]
    if config.GAME == "othello":
        game_sources = [
            "othello_mcts.cpp",
            "othello/OthelloGame.py",
            "othello/OthelloLogic.py",
            "othello/pytorch/OthelloNNet.py",
            "othello/pytorch/NNet.py",
        ]
    else:
        game_sources = [
            "mancala/MancalaGame.py",
            "mancala/MancalaLogic.py",
            "mancala/pytorch/MancalaNNet.py",
            "mancala/pytorch/NNet.py",
        ]
    source_files = common_sources + game_sources
    native_info = None
    if config.GAME == "othello":
        if not native_modules:
            raise RuntimeError("fast_mcts is required; run: python setup.py build_ext --inplace")
        import fast_mcts

        native_path = Path(fast_mcts.__file__).resolve()
        cpp_hash = _sha256(base_dir / "othello_mcts.cpp")
        embedded_hash = getattr(fast_mcts, "source_sha256", None)
        if embedded_hash != cpp_hash:
            raise RuntimeError(
                "fast_mcts is stale relative to othello_mcts.cpp; rebuild it with setup.py"
            )
        native_info = {
            "name": native_path.name,
            "sha256": _sha256(native_path),
            "embedded_source_sha256": embedded_hash,
            "openmp_enabled": bool(getattr(fast_mcts, "openmp_enabled", False)),
            "openmp_max_threads": int(getattr(fast_mcts, "openmp_max_threads", 1)),
        }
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
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": {
            "processor": platform.processor(),
            "machine": platform.machine(),
            "logical_count": os.cpu_count(),
        },
        "threading": {
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "openmp_enabled": native_info.get("openmp_enabled") if native_info else None,
            "openmp_max_threads": native_info.get("openmp_max_threads") if native_info else None,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "source_hashes": {
            relative: _sha256(base_dir / relative)
            for relative in source_files
        },
        "native_module": native_info,
        "performance_implementation": {
            "version": config.IMPLEMENTATION_VERSION,
            "contiguous_replay_ring": True,
            "replay_device_snapshot_per_training_phase": True,
            "gpu_d4_index_gather": config.GAME == "othello",
            "loss_sync_once_per_training_phase": True,
            "native_terminal_has_move_fast_path": config.GAME == "othello",
            "native_search_action_path": config.GAME == "othello",
        },
    }
    if manifest_path.exists():
        import json

        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        invariant_keys = (
            "protocol",
            "source_hashes",
            "native_module",
            "performance_implementation",
        )
        mismatches = [key for key in invariant_keys if existing.get(key) != manifest.get(key)]
        if mismatches and not config.ALLOW_CONFIG_MISMATCH:
            raise ValueError(
                "Existing run_config.json differs in immutable fields: "
                + ", ".join(mismatches)
            )
    else:
        atomic_json_dump(manifest_path, manifest)


def _record_execution_limit(checkpoint_dir, latest_generation):
    """Record staged stopping decisions without making them protocol fields."""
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
    game_name = config.experiment_name()
    checkpoint_dir = base_dir / "experiments" / game_name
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

    restart_checkpoint = checkpoint_dir / "best.pth.tar"
    latest_generation = 0

    if config.GAME == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper

        game = OthelloGame(config.SIZE)
    elif config.GAME == "mancala":
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper

        game = MancalaGame(config.SIZE)
    else:
        raise ValueError(f"Unknown game: {config.GAME}")

    network = NNetWrapper(game)
    if restart_checkpoint.exists():
        saved = network.load_checkpoint(str(checkpoint_dir), restart_checkpoint.name)
        latest_generation = int(saved.get("iteration") or 0)
        if latest_generation <= 0:
            raise ValueError("best.pth.tar does not contain a valid restart generation")
        log.info("Auto-resuming fixed protocol from generation %s", latest_generation)

    allow_past_batch_target = os.environ.get("AZ_BATCH_ALLOW_PAST_TARGET") == "1"
    if config.NUM_ITERS < latest_generation and not allow_past_batch_target:
        raise ValueError(
            f"Requested stop generation {config.NUM_ITERS} is behind the existing "
            f"generation {latest_generation}. Choose {latest_generation} or a larger "
            f"multiple of {config.EVAL_INTERVAL}."
        )
    _record_execution_limit(checkpoint_dir, latest_generation)
    log.info(
        "Requested stop generation: %s (current generation: %s)",
        config.NUM_ITERS,
        latest_generation,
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
        log.info("Online saturation evaluation: enabled")
    else:
        log.info(
            "Online saturation evaluation: disabled; run analyze_saturation.py later"
        )

    if config.NUM_ITERS <= latest_generation:
        log.info(
            "The run is already at or beyond the requested stop generation; "
            "no training was performed"
        )
        if evaluator is not None:
            evaluator.plot_results(game_name, save_path=checkpoint_dir / "saturation_curve.png")
        return

    coach = Coach(game, network, args, evaluator=evaluator)
    if latest_generation > 0:
        coach.loadReplayBuffer(latest_generation)

    start_iteration = latest_generation + 1 if latest_generation > 0 else 1
    coach.learn(start_iter=start_iteration)
    if evaluator is not None:
        evaluator.plot_results(game_name, save_path=checkpoint_dir / "saturation_curve.png")


def main():
    base_dir = Path(__file__).resolve().parent
    experiments_dir = base_dir / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    # One global lock deliberately serializes all sizes and seeds.  Running
    # multiple jobs on the same CPU/GPU would make wall-time comparisons depend
    # on resource contention and could corrupt a same-condition checkpoint.
    with ExperimentLock(experiments_dir / ".fixed_protocol_training.lock"):
        _run_locked(base_dir)


if __name__ == "__main__":
    main()
