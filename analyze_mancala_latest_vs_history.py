"""Fixed-anchor history analysis for the isolated Mancala protocol."""

from __future__ import annotations

from mancala_protocol import apply


apply()

import analyze_latest_vs_history
from mancala_manifest import validate_current_sources
from mancala_native import evaluate_pair


_base_validate = analyze_latest_vs_history._validate_evaluation_identity


def _validate_mancala_identity(base_dir, manifest):
    validate_current_sources(base_dir, manifest)
    _base_validate(base_dir, manifest)


analyze_latest_vs_history._validate_evaluation_identity = _validate_mancala_identity
analyze_latest_vs_history.evaluate_pair = evaluate_pair


def main():
    analyze_latest_vs_history.main()


if __name__ == "__main__":
    main()
