"""Rebuild fixed-protocol saturation results from saved checkpoints."""

import glob
import logging
import os
import re
from pathlib import Path

import coloredlogs

import config
from saturator import SaturationDetector
from utils import dotdict


log = logging.getLogger(__name__)
coloredlogs.install(level="INFO")


class MockCoach:
    def __init__(self, game, nnet, args):
        self.game = game
        self.nnet = nnet
        self.args = args

    @staticmethod
    def getCheckpointFile(iteration):
        return f"checkpoint_{iteration}.pth.tar"


def main():
    base_dir = Path(__file__).resolve().parent
    game_name = config.experiment_name()
    checkpoint_dir = base_dir / "experiments" / game_name
    args = dotdict({
        "checkpoint": str(checkpoint_dir),
        "numMCTSSims": config.NUM_MCTS_SIMS,
    })

    if config.GAME == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper
        game = OthelloGame(config.SIZE)
    else:
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper
        game = MancalaGame(config.SIZE)

    network = NNetWrapper(game)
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

    generations = []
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
    detector.plot_results(game_name, checkpoint_dir / "saturation_curve.png")
    log.info("Saturation analysis complete: %s", checkpoint_dir)


if __name__ == "__main__":
    main()
