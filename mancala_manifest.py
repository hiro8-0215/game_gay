"""Immutable run manifest for the isolated Mancala protocol."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch

import config
from experiment_utils import atomic_json_dump


SOURCE_FILES = (
    "config.py",
    "mancala_protocol.py",
    "mancala_manifest.py",
    "mancala_saturator.py",
    "mancala_native.py",
    "mancala_mcts.cpp",
    "setup_mancala.py",
    "run_mancala_experiment.py",
    "run_all_mancala_seeds.py",
    "analyze_saturation.py",
    "analyze_mancala_saturation.py",
    "analyze_all_mancala_saturation.py",
    "analyze_latest_vs_history.py",
    "analyze_mancala_latest_vs_history.py",
    "validate_mancala_protocol.py",
    "validate_all_mancala_protocols.py",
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
    "mancala/MancalaGame.py",
    "mancala/MancalaLogic.py",
    "mancala/pytorch/MancalaNNet.py",
    "mancala/pytorch/NNet.py",
)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _native_info(base_dir):
    try:
        import fast_mancala
    except ImportError as exc:
        raise RuntimeError(
            "fast_mancala is required; run: "
            "python setup_mancala.py build_ext --inplace"
        ) from exc
    native_path = Path(fast_mancala.__file__).resolve()
    source_hash = _sha256(base_dir / "mancala_mcts.cpp")
    embedded_hash = getattr(fast_mancala, "source_sha256", None)
    if embedded_hash != source_hash:
        raise RuntimeError(
            "fast_mancala is stale relative to mancala_mcts.cpp; rebuild it"
        )
    return {
        "name": native_path.name,
        "sha256": _sha256(native_path),
        "embedded_source_sha256": embedded_hash,
        "openmp_enabled": bool(getattr(fast_mancala, "openmp_enabled", False)),
        "openmp_max_threads": int(
            getattr(fast_mancala, "openmp_max_threads", 1)
        ),
    }


def validate_current_sources(base_dir, manifest):
    if manifest.get("protocol") != config.protocol_dict():
        raise ValueError("Mancala run protocol does not match the selected settings")
    recorded = manifest.get("source_hashes", {})
    mismatches = [
        relative for relative in SOURCE_FILES
        if not (base_dir / relative).is_file()
        or recorded.get(relative) != _sha256(base_dir / relative)
    ]
    if mismatches:
        raise ValueError(
            "Mancala source files differ from the training run: "
            + ", ".join(mismatches)
        )
    if manifest.get("native_module") != _native_info(base_dir):
        raise ValueError(
            "Native Mancala module differs from the training run manifest"
        )


def write_or_validate_manifest(checkpoint_dir, base_dir):
    manifest_path = checkpoint_dir / "run_config.json"
    native_info = _native_info(base_dir)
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
            "openmp_enabled": native_info["openmp_enabled"],
            "openmp_max_threads": native_info["openmp_max_threads"],
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "source_hashes": {
            relative: _sha256(base_dir / relative) for relative in SOURCE_FILES
        },
        "native_module": native_info,
        "performance_implementation": {
            "version": config.IMPLEMENTATION_VERSION,
            "contiguous_replay_ring": True,
            "replay_device_snapshot_per_training_phase": True,
            "gpu_symmetry_augmentation": False,
            "loss_sync_once_per_training_phase": True,
            "self_play_backend": "parallel_native_kalah_mcts_batched_nn",
            "evaluation_backend": "parallel_native_kalah_arena_batched_nn",
            "native_acceleration": True,
            "extra_turn_value_sign_aware": True,
        },
    }
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        invariant_keys = (
            "protocol",
            "source_hashes",
            "native_module",
            "performance_implementation",
        )
        mismatches = [
            key for key in invariant_keys
            if existing.get(key) != manifest.get(key)
        ]
        if mismatches and not config.ALLOW_CONFIG_MISMATCH:
            raise ValueError(
                "Existing Mancala run differs in immutable fields: "
                + ", ".join(mismatches)
            )
        validate_current_sources(base_dir, existing)
    else:
        atomic_json_dump(manifest_path, manifest)
