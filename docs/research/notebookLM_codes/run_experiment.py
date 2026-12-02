import logging
import os
import coloredlogs

# config.py から設定をインポート
import config

from Coach import Coach
from saturator import SaturationDetector
from utils import *

log = logging.getLogger(__name__)
coloredlogs.install(level='INFO')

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

    # ==========================================
    # Auto-Resume Logic (自動再開)
    # ==========================================
    import glob
    import re
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pth.tar"))
    latest_gen = 0
    for cp in checkpoints:
        match = re.search(r'checkpoint_(\d+)\.pth\.tar', cp)
        if match:
            gen = int(match.group(1))
            if gen > latest_gen:
                latest_gen = gen

    if latest_gen > 0:
        args_dict.load_model = True
        args_dict.load_folder_file = (checkpoint_dir, f'checkpoint_{latest_gen}.pth.tar')
        log.info(f"*** 自動再開 (Auto-Resume): 世代 {latest_gen} から学習を再開します ***")

    if config.GAME == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper as nn
        g = OthelloGame(config.SIZE)
        nnet = nn(g)
    elif config.GAME == "mancala":
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper as nn
        g = MancalaGame(config.SIZE)
        nnet = nn(g)
    else:
        raise ValueError(f"Unknown game: {config.GAME}")

    if args_dict.load_model:
        log.info('Loading checkpoint "%s/%s"...', args_dict.load_folder_file[0], args_dict.load_folder_file[1])
        nnet.load_checkpoint(args_dict.load_folder_file[0], args_dict.load_folder_file[1])

    log.info(f"Setting up Saturation Detector (Interval: {config.EVAL_INTERVAL}, Gap: {config.COMPARE_GAP})")
    saturator = SaturationDetector(
        game=g, 
        eval_interval=config.EVAL_INTERVAL, 
        compare_gap=config.COMPARE_GAP,
        consecutive_count=5,
        num_eval_games=config.NUM_EVAL_GAMES
    )

    log.info('Loading the Coach...')
    c = Coach(g, nnet, args_dict, evaluator=saturator)

    if args_dict.load_model:
        log.info("Loading 'trainExamples' from file...")
        c.loadTrainExamples()

    log.info(f"Starting the learning process for {game_name}...")
    start_iter = latest_gen + 1 if latest_gen > 0 else 1
    c.learn(start_iter=start_iter)

    # 学習終了後に自動でグラフを出力する
    saturator.plot_results(game_name, save_path=f'./experiments/{game_name}/saturation_curve.png')

if __name__ == "__main__":
    main()
