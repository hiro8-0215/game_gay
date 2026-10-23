"""Evaluate two fixed-protocol checkpoints with paired openings."""

import argparse
import glob
import logging
import re
from pathlib import Path

import coloredlogs

import config
from evaluation import evaluate_pair


log = logging.getLogger(__name__)
coloredlogs.install(level="INFO")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-x", "--gen-x", type=int, default=None)
    parser.add_argument("-y", "--gen-y", type=int, default=0)
    parser.add_argument("--games", type=int, default=config.NUM_EVAL_GAMES)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    folder = base_dir / "experiments" / config.experiment_name()
    generations = []
    for path in glob.glob(str(folder / "checkpoint_*.pth.tar")):
        match = re.search(r"checkpoint_(\d+)\.pth\.tar$", path)
        if match:
            generations.append(int(match.group(1)))
    if not generations:
        raise RuntimeError(f"No checkpoints found in {folder}")
    gen_x = max(generations) if args.gen_x is None else args.gen_x

    if config.GAME == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper
        game = OthelloGame(config.SIZE)
    else:
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper
        game = MancalaGame(config.SIZE)

    model_x, model_y = NNetWrapper(game), NNetWrapper(game)
    model_x.load_checkpoint(
        str(folder), f"checkpoint_{gen_x}.pth.tar",
        load_training_state=False, restore_rng=False,
    )
    model_y.load_checkpoint(
        str(folder), f"checkpoint_{args.gen_y}.pth.tar",
        load_training_state=False, restore_rng=False,
    )
    result = evaluate_pair(game, model_x, model_y, num_games=args.games)
    log.info("Gen %s vs Gen %s: %s", gen_x, args.gen_y, result.as_dict())


if __name__ == "__main__":
    main()
