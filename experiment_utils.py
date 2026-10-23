"""Reproducibility and atomic persistence helpers for experiments."""

from __future__ import annotations

import json
import os
import random
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Required by deterministic CUDA matrix multiplications.  It must be set
# before the first CUDA context is initialized.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch


class ExperimentLock:
    """Non-blocking, process-lifetime lock for exclusive fixed-protocol training."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self._handle = self.path.open("r+b")
        if self.path.stat().st_size == 0:
            self._handle.write(b" ")
            self._handle.flush()
        self._handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            self._handle.seek(1)
            owner = self._handle.read().decode("utf-8", errors="replace").strip()
            self._handle.close()
            self._handle = None
            detail = f" Current owner metadata: {owner}" if owner else ""
            raise RuntimeError(
                "Another fixed-protocol training process is already running; "
                f"concurrent runs would invalidate wall-time comparisons.{detail}"
            ) from exc

        metadata = json.dumps({
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }, ensure_ascii=False)
        self._handle.seek(0)
        self._handle.write((" " + metadata).encode("utf-8"))
        self._handle.truncate()
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.seek(0)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._handle is None:
            return False
        try:
            self._handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None
        return False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # Loading a checkpoint with map_location=device may move RNG byte tensors
    # to CUDA, while PyTorch's RNG restore APIs require CPU ByteTensors.
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["torch_cuda"]])


def atomic_json_dump(path: str | os.PathLike, data: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_npz(path: str | os.PathLike, **arrays) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp.npz")
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, target)
    finally:
        if temp.exists():
            temp.unlink()
