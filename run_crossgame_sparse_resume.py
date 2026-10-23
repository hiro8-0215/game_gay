"""Resume a legacy dense Hex 4x4 run with five-generation snapshots."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import crossgame_config as config
import run_crossgame_experiment
from experiment_utils import atomic_json_dump


if config.GAME != "hex" or config.SIZE != 4:
    raise ValueError("This compatibility entry point is only for Hex 4x4")
if not config.DENSE_4X4_CHECKPOINTS:
    raise ValueError("The existing dense manifest must be selected for validation")


_original_manifest_writer = run_crossgame_experiment._write_or_validate_manifest


def _validate_then_use_sparse_persistence(checkpoint_dir, base_dir):
    _original_manifest_writer(checkpoint_dir, base_dir)
    config.DENSE_4X4_CHECKPOINTS = False
    path = checkpoint_dir / "persistence_amendments.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"schema_version": 1, "requests": []}
    payload["requests"].append({
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_manifest_checkpoint_interval": 1,
        "future_numbered_checkpoint_interval": 5,
        "scope": "numbered_historical_snapshots_only",
        "learning_state_changed": False,
    })
    atomic_json_dump(path, payload)


run_crossgame_experiment._write_or_validate_manifest = (
    _validate_then_use_sparse_persistence
)


if __name__ == "__main__":
    run_crossgame_experiment.main()
