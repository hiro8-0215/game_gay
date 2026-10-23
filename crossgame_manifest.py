"""Validate the immutable implementation identity of a cross-game run."""

from __future__ import annotations

import hashlib
from pathlib import Path

import fast_placement

from run_crossgame_experiment import _source_files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_current_sources(base_dir: Path, manifest: dict) -> None:
    """Refuse post-hoc evaluation if its game/search implementation changed."""
    recorded = manifest.get("source_hashes") or {}
    mismatches: list[str] = []
    for relative in _source_files():
        path = base_dir / relative
        if not path.is_file() or recorded.get(relative) != _sha256(path):
            mismatches.append(relative)

    native = manifest.get("native_module") or {}
    native_path = Path(fast_placement.__file__).resolve()
    if (
        native.get("name") != native_path.name
        or native.get("sha256") != _sha256(native_path)
        or native.get("embedded_source_sha256")
        != getattr(fast_placement, "source_sha256", None)
    ):
        mismatches.append(native_path.name)

    if mismatches:
        raise ValueError(
            "Cross-game evaluation implementation differs from the saved run: "
            + ", ".join(mismatches)
        )
