"""Fixed-anchor history analysis for Connect Four and Hex fixed-v4 runs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import analyze_latest_vs_history as _analysis
import crossgame_config as config
from crossgame_evaluation import evaluate_pair
from crossgame_manifest import validate_current_sources
from crossgame_nnet import NNetWrapper


def _game_and_network():
    if config.GAME == "connect4":
        from connect4.FixedConnect4Game import FixedConnect4Game

        return FixedConnect4Game(), NNetWrapper
    from hex.HexGame import HexGame

    return HexGame(config.SIZE), NNetWrapper


def _validate_evaluation_identity(base_dir, manifest):
    validate_current_sources(base_dir, manifest)


_base_analysis_config = _analysis._analysis_config


def _analysis_config(*args, **kwargs):
    payload = _base_analysis_config(*args, **kwargs)
    payload["crossgame_wrapper_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    payload["crossgame_manifest_validator_sha256"] = hashlib.sha256(
        Path(__file__).with_name("crossgame_manifest.py").read_bytes()
    ).hexdigest()
    return payload


# Reuse the already validated plotting/resume implementation while binding it
# to this protocol's game, network, native arena and manifest identity.
_analysis.config = config
_analysis.evaluate_pair = evaluate_pair
_analysis._game_and_network = _game_and_network
_analysis._validate_evaluation_identity = _validate_evaluation_identity
_analysis._analysis_config = _analysis_config


def main():
    _analysis.main()


if __name__ == "__main__":
    main()
