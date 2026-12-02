import os
import logging
import coloredlogs
import glob

import numpy as np
import torch
import matplotlib.pyplot as plt

import config
from utils import dotdict
from analyze_rates import evaluate_pair

log = logging.getLogger(__name__)
coloredlogs.install(level='INFO')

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

    nnet_champ = nn(g)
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

    # Use the requested champion model if available, else max
    champ_iter = 200
    if champ_iter not in iters:
        champ_iter = max(iters)
        log.warning(f"Gen 200 not found. Using highest available: Gen {champ_iter}")

    log.info(f"Loading Champion Model: Gen {champ_iter}")
    nnet_champ.load_checkpoint(folder=checkpoint_dir, filename=f'checkpoint_{champ_iter}.pth.tar')

    import json
    json_path = os.path.join(checkpoint_dir, f'champion_{champ_iter}_data.json')
    
    # Try to load existing data to skip 35 min evaluation
    if os.path.exists(json_path):
        log.info(f"Loading cached evaluation data from {json_path}")
        with open(json_path, 'r') as f:
            data = json.load(f)
    else:
        data = {
            'generations': [],
            'champ_win_rates': [],
            'draw_rates': [],
            'first_player_win_rates': [],
            'second_player_win_rates': [],
        }
        
        num_games = getattr(config, 'NUM_EVAL_GAMES', 50)
        num_sims = config.NUM_MCTS_SIMS
        board_size = g.n

        eval_gap = 5
        eval_iters = [i for i in iters if i % eval_gap == 0 and i > 0]
        
        for past_iter in eval_iters:
            past_file = f'checkpoint_{past_iter}.pth.tar'
            
            log.info(f"--- Champion(Gen {champ_iter}) vs Gen {past_iter} ---")
            
            nnet_old.load_checkpoint(folder=checkpoint_dir, filename=past_file)
            
            results = evaluate_pair(g, nnet_champ, nnet_old, num_games, num_sims, board_size)
            
            champ_wins = results['new_wins_as_first'] + results['new_wins_as_second']
            total_draws = results['draws_new_first'] + results['draws_new_second']
            
            first_wins = results['new_wins_as_first'] + results['old_wins_as_first']
            second_wins = results['new_wins_as_second'] + results['old_wins_as_second']
            
            data['generations'].append(past_iter)
            data['champ_win_rates'].append(champ_wins / num_games)
            data['draw_rates'].append(total_draws / num_games)
            
            data['first_player_win_rates'].append(first_wins / num_games)
            data['second_player_win_rates'].append(second_wins / num_games)
            
        # Save to cache
        with open(json_path, 'w') as f:
            json.dump(data, f)
        log.info(f"Saved evaluation data to {json_path}")

    if len(data['generations']) == 0:
        log.error("Not enough data to plot.")
        return

    # グラフのプロット (3-panel)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 14), sharex=True)
    fig.suptitle(f"AlphaZero Champion Analysis - Gen {champ_iter}\\nChampion Win Rate vs Historical Models", fontsize=16, fontweight='bold')

    x = np.array(data['generations'])
    y_win = np.array(data['champ_win_rates'])
    y_draw = np.array(data['draw_rates'])
    y_first = np.array(data['first_player_win_rates'])
    y_second = np.array(data['second_player_win_rates'])

    # 1. Champion Win Rate
    ax1.plot(x, y_win, marker='o', label="Win Rate vs Historical", color='#1f77b4')
    ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.6, label='50%')
    ax1.axhspan(0.45, 0.55, color='gray', alpha=0.1)
    ax1.set_title("Champion Win Rate (vs X-Gen Prior)")
    ax1.set_ylabel("Win Rate")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend()

    # 2. Draw Rate
    ax2.plot(x, y_draw, marker='s', label="Draw Rate", color='#ff7f0e')
    ax2.axhline(y=0.0, color='g', linestyle='--', alpha=0.6, label='0% (No Draws)')
    ax2.set_title("Draw Rate (引き分け率)")
    ax2.set_ylabel("Draw Rate")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend()

    # 3. Game Outcome Breakdown (First/Second/Draws)
    ax3.fill_between(x, 0, y_first, color='#e15759', alpha=0.8, label="First Player Wins")
    ax3.fill_between(x, y_first, y_first + y_second, color='#59a14f', alpha=0.8, label="Second Player Wins")
    ax3.fill_between(x, y_first + y_second, 1.0, color='#bab0ac', alpha=0.5, label="Draws")
    
    ax3.set_title("Game Outcome Breakdown (全50対局の割合)")
    ax3.set_xlabel("Historical Generation")
    ax3.set_ylabel("Proportion")
    ax3.set_ylim(0, 1.0)
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.legend(loc='upper right')

    save_path = os.path.join(checkpoint_dir, f'champion_{champ_iter}_analysis.png')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=150)
    log.info(f"Saved Champion Analysis curve to {save_path}")

if __name__ == "__main__":
    main()
