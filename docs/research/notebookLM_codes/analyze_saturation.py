import os
import logging
import coloredlogs
import glob

import config
from saturator import SaturationDetector
from utils import dotdict

log = logging.getLogger(__name__)
coloredlogs.install(level='INFO')

class MockCoach:
    def __init__(self, game, nnet, args):
        self.game = game
        self.nnet = nnet
        self.args = args
    def getCheckpointFile(self, iteration):
        return 'checkpoint_' + str(iteration) + '.pth.tar'

def main():
    game_name = f"{config.GAME}_{config.SIZE}"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_dir = os.path.join(base_dir, 'experiments', game_name)
    
    args_dict = dotdict({
        'numIters': config.NUM_ITERS,
        'numEps': config.NUM_EPS,
        'tempThreshold': config.TEMP_THRESHOLD,
        'maxlenOfQueue': config.MAXLEN_QUEUE,
        'numItersForTrainExamplesHistory': config.HISTORY_ITERS,
        'cpuct': 1,
        'cpuct_init': config.CPUCT_INIT,
        'dirichletAlpha': config.DIRICHLET_ALPHA,
        'checkpoint': checkpoint_dir,
        'load_model': False,
        'load_folder_file': (checkpoint_dir, 'best.pth.tar'),
        'numMCTSSims': config.NUM_MCTS_SIMS,
        'arenaBatched': True,
    })

    if config.GAME == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper as nn
        g = OthelloGame(config.SIZE)
    elif config.GAME == "mancala":
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper as nn
        g = MancalaGame(config.SIZE)
    else:
        raise ValueError(f"Unknown game: {config.GAME}")

    nnet = nn(g)
    coach = MockCoach(g, nnet, args_dict)

    saturator = SaturationDetector(
        game=g, 
        eval_interval=config.EVAL_INTERVAL, 
        compare_gap=config.COMPARE_GAP,
        consecutive_count=5,
        num_eval_games=config.NUM_EVAL_GAMES
    )

    log.info(f"Scanning for checkpoints in {checkpoint_dir}...")
    
    if not os.path.exists(checkpoint_dir):
        log.error(f"Directory {checkpoint_dir} does not exist. Please run training first.")
        return

    # Find all checkpoints and sort them by iteration
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, 'checkpoint_*.pth.tar'))
    
    iters = []
    for f in checkpoint_files:
        basename = os.path.basename(f)
        # e.g., checkpoint_12.pth.tar
        num_str = basename.replace('checkpoint_', '').replace('.pth.tar', '')
        if num_str.isdigit():
            iters.append(int(num_str))
            
    iters.sort()

    if not iters:
        log.error("No checkpoints found. Please run the training script first.")
        return

    log.info(f"Found {len(iters)} checkpoints. Analyzing saturation based on config (Interval={config.EVAL_INTERVAL}, Gap={config.COMPARE_GAP})...")

    for current_iter in iters:
        # Check if we should evaluate this iteration
        if current_iter < config.COMPARE_GAP:
            continue
        if current_iter % config.EVAL_INTERVAL != 0:
            continue
            
        # Ensure the past model exists
        past_model_file = coach.getCheckpointFile(current_iter - config.COMPARE_GAP)
        if not os.path.exists(os.path.join(checkpoint_dir, past_model_file)):
            log.warning(f"Past model {past_model_file} not found. Skipping Gen {current_iter}.")
            continue

        log.info(f"Loading Gen {current_iter} into NNet...")
        try:
            nnet.load_checkpoint(folder=checkpoint_dir, filename=coach.getCheckpointFile(current_iter))
        except Exception as e:
            log.error(f"Failed to load checkpoint {current_iter}: {e}")
            continue
            
        # This will pit 'nnet' against the past model
        is_saturated = saturator.evaluate(coach, current_iter)
        if is_saturated:
            log.info("Saturation detected! Stopping evaluation early.")
            break

    # Plot saturation
    save_path = os.path.join(checkpoint_dir, 'saturation_curve.png')
    saturator.plot_results(game_name, save_path=save_path)
    log.info(f"Analysis complete. Graph saved to {save_path}")

if __name__ == "__main__":
    main()
