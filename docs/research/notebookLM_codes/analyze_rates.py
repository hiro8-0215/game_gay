"""
analyze_rates.py - 勝敗引き分けの割合ベースでの分析スクリプト

ユーザーの要望に基づき、勝率（Win Rate）という単一の指標ではなく、
「新モデルの勝率」「新モデルの敗北率」「引き分け率」を
総対戦数に対する割合（%）の積み上げグラフとして可視化します。
"""

import os
import logging
import coloredlogs
import glob

import numpy as np
import torch
import matplotlib.pyplot as plt

import config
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

def evaluate_pair(game, nnet_new, nnet_old, num_games, num_sims, board_size):
    import fast_mcts
    
    arena = fast_mcts.ParallelArena(num_games, num_sims, board_size)
    
    nnet_new.nnet.eval()
    nnet_old.nnet.eval()
    
    while not arena.is_finished():
        boards_m1 = arena.get_states_to_evaluate(1)
        if boards_m1.shape[0] > 0:
            boards_tensor = torch.as_tensor(boards_m1, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    pi_m1, v_m1 = nnet_new.nnet(boards_tensor)
                pi_m1 = torch.exp(pi_m1)
            arena.set_evaluations(1, pi_m1.cpu().numpy(), v_m1.cpu().numpy())
        
        boards_m2 = arena.get_states_to_evaluate(2)
        if boards_m2.shape[0] > 0:
            boards_tensor = torch.as_tensor(boards_m2, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    pi_m2, v_m2 = nnet_old.nnet(boards_tensor)
                pi_m2 = torch.exp(pi_m2)
            arena.set_evaluations(2, pi_m2.cpu().numpy(), v_m2.cpu().numpy())
            
    m1_wins_first, m2_wins_second, draws_first, m1_wins_second, m2_wins_first, draws_second = arena.get_results()
    
    return {
        'new_wins_as_first': m1_wins_first,
        'old_wins_as_second': m2_wins_second,
        'draws_new_first': draws_first,
        'new_wins_as_second': m1_wins_second,
        'old_wins_as_first': m2_wins_first,
        'draws_new_second': draws_second
    }

def main():
    game_name = config.GAME
    if hasattr(config, 'SIZE'):
        game_name += f"_{config.SIZE}"
        
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_dir = os.path.join(script_dir, 'experiments', game_name)
    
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

    nnet_new = nn(g)
    nnet_old = nn(g)

    log.info(f"Scanning for checkpoints in {checkpoint_dir}...")
    
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, 'checkpoint_*.pth.tar'))
    iters = []
    for f in checkpoint_files:
        basename = os.path.basename(f)
        num_str = basename.replace('checkpoint_', '').replace('.pth.tar', '')
        if num_str.isdigit():
            iters.append(int(num_str))
    iters.sort()

    if not iters:
        log.error("No checkpoints found.")
        return

    data = {
        'generations': [],
        'new_win_rates': [],
        'new_loss_rates': [],
        'draw_rates': [],
        'first_player_win_rates': [],
        'second_player_win_rates': [],
        'total_games': config.NUM_EVAL_GAMES,
    }
    
    num_games = config.NUM_EVAL_GAMES
    num_sims = config.NUM_MCTS_SIMS
    board_size = g.n

    for current_iter in iters:
        if current_iter < config.COMPARE_GAP:
            continue
        if current_iter % config.EVAL_INTERVAL != 0:
            continue
        
        past_iter = current_iter - config.COMPARE_GAP
        past_file = f'checkpoint_{past_iter}.pth.tar'
        new_file = f'checkpoint_{current_iter}.pth.tar'
        
        if not os.path.exists(os.path.join(checkpoint_dir, past_file)):
            continue
        
        log.info(f"--- Gen {current_iter} vs Gen {past_iter} ---")
        
        nnet_new.load_checkpoint(folder=checkpoint_dir, filename=new_file)
        nnet_old.load_checkpoint(folder=checkpoint_dir, filename=past_file)
        
        results = evaluate_pair(g, nnet_new, nnet_old, num_games, num_sims, board_size)
        
        # 新モデルの勝敗
        new_wins = results['new_wins_as_first'] + results['new_wins_as_second']
        new_losses = results['old_wins_as_second'] + results['old_wins_as_first']
        total_draws = results['draws_new_first'] + results['draws_new_second']
        
        # 先手後手の勝敗
        first_wins = results['new_wins_as_first'] + results['old_wins_as_first']
        second_wins = results['new_wins_as_second'] + results['old_wins_as_second']
        
        # 割合計算
        data['generations'].append(current_iter)
        data['new_win_rates'].append(new_wins / num_games)
        data['new_loss_rates'].append(new_losses / num_games)
        data['draw_rates'].append(total_draws / num_games)
        
        data['first_player_win_rates'].append(first_wins / num_games)
        data['second_player_win_rates'].append(second_wins / num_games)

    if len(data['generations']) == 0:
        log.error("Not enough data to plot.")
        return

    # グラフのプロット
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"AlphaZero Rate Analysis - {game_name}\\n(Proportion of Total Games)", fontsize=16, fontweight='bold')

    x = np.array(data['generations'])
    
    # 1. 新モデルのパフォーマンス（勝ち・負け・引き分けの割合）
    ax1 = axes[0]
    y_win = np.array(data['new_win_rates'])
    y_loss = np.array(data['new_loss_rates'])
    y_draw = np.array(data['draw_rates'])
    
    ax1.fill_between(x, 0, y_win, color='#4e79a7', alpha=0.8, label="New Model Wins")
    ax1.fill_between(x, y_win, y_win + y_loss, color='#e15759', alpha=0.8, label="New Model Losses (Old Model Wins)")
    ax1.fill_between(x, y_win + y_loss, 1.0, color='#bab0ac', alpha=0.5, label="Draws")
    
    ax1.set_ylabel("Proportion")
    ax1.set_title(f"New Model Performance (vs {config.COMPARE_GAP}-Gen Prior)")
    ax1.set_ylim(0, 1.0)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right')

    # 2. 先手・後手の有利不利（先手勝ち・後手勝ち・引き分けの割合）
    ax2 = axes[1]
    y_first = np.array(data['first_player_win_rates'])
    y_second = np.array(data['second_player_win_rates'])
    y_draw2 = np.array(data['draw_rates']) # draws are same
    
    ax2.fill_between(x, 0, y_first, color='#e15759', alpha=0.8, label="First Player Wins")
    ax2.fill_between(x, y_first, y_first + y_second, color='#59a14f', alpha=0.8, label="Second Player Wins")
    ax2.fill_between(x, y_first + y_second, 1.0, color='#bab0ac', alpha=0.5, label="Draws")
    
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Proportion")
    ax2.set_title("First vs Second Player Advantage")
    ax2.set_ylim(0, 1.0)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    save_path = os.path.join(checkpoint_dir, 'rate_analysis_curve.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    log.info(f"Saved Rate Analysis curve to {save_path}")

if __name__ == "__main__":
    main()
