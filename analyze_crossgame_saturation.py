"""Rebuild Connect Four/Hex rolling saturation results from checkpoints."""

from __future__ import annotations

import glob
import json
import logging
import re
from pathlib import Path

try:
    import coloredlogs
except ImportError:
    coloredlogs = None

import crossgame_config as config
from crossgame_manifest import validate_current_sources
from crossgame_nnet import NNetWrapper
from crossgame_saturator import SaturationDetector
from experiment_utils import ExperimentLock
from utils import dotdict


log = logging.getLogger(__name__)
if coloredlogs is not None:
    coloredlogs.install(level="INFO")
else:
    logging.basicConfig(level=logging.INFO)


class MockCoach:
    def __init__(self, game, nnet, args):
        self.game = game
        self.nnet = nnet
        self.args = args

    @staticmethod
    def getCheckpointFile(iteration):
        return f"checkpoint_{iteration}.pth.tar"


def _game():
    if config.GAME == "connect4":
        from connect4.FixedConnect4Game import FixedConnect4Game

        return FixedConnect4Game()
    from hex.HexGame import HexGame

    return HexGame(config.SIZE)


def _run(base_dir: Path) -> None:
    checkpoint_dir = base_dir / "experiments" / config.experiment_name()
    manifest_path = checkpoint_dir / "run_config.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cross-game run manifest does not exist: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("protocol") != config.protocol_dict():
        raise ValueError("Run protocol differs from the selected CG_* settings")
    validate_current_sources(base_dir, manifest)

    game = _game()
    network = NNetWrapper(game)
    args = dotdict({
        "checkpoint": str(checkpoint_dir),
        "numMCTSSims": config.NUM_MCTS_SIMS,
    })
    coach = MockCoach(game, network, args)
    detector = SaturationDetector(
        game,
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
    generations: list[int] = []
    for path in glob.glob(str(checkpoint_dir / "checkpoint_*.pth.tar")):
        match = re.search(r"checkpoint_(\d+)\.pth\.tar$", path)
        if match:
            generations.append(int(match.group(1)))
    for generation in sorted(generations):
        if generation < config.COMPARE_GAP or generation % config.EVAL_INTERVAL:
            continue
        network.load_checkpoint(
            str(checkpoint_dir),
            f"checkpoint_{generation}.pth.tar",
            load_training_state=False,
            restore_rng=False,
        )
        detector.evaluate(coach, generation)
    detector.plot_results(config.experiment_name(), checkpoint_dir / "saturation_curve.png")
    log.info("Cross-game saturation analysis complete: %s", checkpoint_dir)


def main():
    base_dir = Path(__file__).resolve().parent
    with ExperimentLock(base_dir / "experiments" / ".fixed_protocol_training.lock"):
        _run(base_dir)


if __name__ == "__main__":
    main()
