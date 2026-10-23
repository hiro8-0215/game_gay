"""Audited post-hoc extension of the unchanged Mancala-v1 run to Gen 500.

Mancala-v1 originally registered Gen 200 as its stopping ceiling.  The user
requested a uniform seed42 observation horizon of Gen 500 after the primary
saturation result was already obtained.  This entry point changes only that
stopping decision.  The immutable run manifest and every learning/search
hyperparameter remain the original Mancala-v1 values; the amendment is logged
beside the run for reporting.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from experiment_utils import atomic_json_dump


if os.environ.get("AZ_GAME", "").lower() != "mancala":
    raise ValueError("AZ_GAME=mancala is required")
if int(os.environ.get("AZ_SEED", "-1")) != 42:
    raise ValueError("The uniform Mancala extension is restricted to seed42")
if int(os.environ.get("AZ_NUM_ITERS", "0")) != 500:
    raise ValueError("The audited uniform Mancala extension target must be Gen 500")

import mancala_protocol


_registered_max = mancala_protocol.MAX_GENERATION
mancala_protocol.MAX_GENERATION = 500
try:
    import run_mancala_experiment as dedicated_entry
finally:
    # protocol_dict() must continue to describe the immutable original run.
    mancala_protocol.MAX_GENERATION = _registered_max

import run_experiment


_original_manifest_writer = run_experiment._write_or_validate_manifest


def _validate_then_record_extension(checkpoint_dir, base_dir):
    _original_manifest_writer(checkpoint_dir, base_dir)
    path = checkpoint_dir / "uniform_horizon_extension.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"schema_version": 1, "requests": []}
    payload["requests"].append({
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_pre_registered_max_generation": _registered_max,
        "requested_stop_generation": 500,
        "reason": "post_hoc_uniform_seed42_observation_horizon",
        "learning_or_search_parameter_changed": False,
        "reporting_requirement": (
            "Disclose that Gen 201-500 is a post-hoc extension beyond the "
            "original Mancala-v1 stopping ceiling"
        ),
    })
    atomic_json_dump(path, payload)


run_experiment._write_or_validate_manifest = _validate_then_record_extension


if __name__ == "__main__":
    dedicated_entry.main()
