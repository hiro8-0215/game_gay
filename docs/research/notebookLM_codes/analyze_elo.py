"""
analyze_elo.py - 最終モデル vs 全過去モデルの絶対強度分析

AlphaZero論文のEloレーティング推移と同じ思想:
最終（最強）モデルを固定し、各世代のモデルと対戦させることで、
学習を通じた「絶対的な強さの推移」を可視化する。

出力グラフ:
  1. 最終モデルの勝率推移（対各世代）→ 右に行くほど50%に近づくのが理想
  2. 先手/後手/引き分けの内訳 → 後手必勝を発見しているかの証拠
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


def evaluate_pair(game, nnet_anchor, nnet_target, num_games, num_sims, board_size):
    """Anchor（最終モデル）vs Target（過去モデル）を対戦させる"""
    import fast_mcts
    
    arena = fast_mcts.ParallelArena(num_games, num_sims, board_size)
    
    nnet_anchor.nnet.eval()
    nnet_target.nnet.eval()
    
    while not arena.is_finished():
        boards_m1 = arena.get_states_to_evaluate(1)
        if boards_m1.shape[0] > 0:
            # AlphaZero極限高速化: ゼロコピー転送
            boards_tensor = torch.as_tensor(boards_m1, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    pi, v = nnet_anchor.nnet(boards_tensor)
                pi = torch.exp(pi)
            arena.set_evaluations(1, pi.cpu().numpy(), v.cpu().numpy())
        
        boards_m2 = arena.get_states_to_evaluate(2)
        if boards_m2.shape[0] > 0:
            # AlphaZero極限高速化: ゼロコピー転送
            boards_tensor = torch.as_tensor(boards_m2, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    pi, v = nnet_target.nnet(boards_tensor)
                pi = torch.exp(pi)
            arena.set_evaluations(2, pi.cpu().numpy(), v.cpu().numpy())
    
    m1_wins_first, m2_wins_second, draws_first, m1_wins_second, m2_wins_first, draws_second = arena.get_results()
    
    return {
        'anchor_wins_as_first': m1_wins_first,
        'target_wins_as_second': m2_wins_second,
        'draws_anchor_first': draws_first,
        'anchor_wins_as_second': m1_wins_second,
        'target_wins_as_first': m2_wins_first,
        'draws_anchor_second': draws_second,
    }


def plot_elo_analysis(data, anchor_gen, game_name, save_path):
    """2段構成: 最終モデル勝率 / 先手後手引き分け内訳"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f'Absolute Strength Analysis - {game_name}\n(Anchor: Gen {anchor_gen} vs All Past Models)',
                 fontsize=15, fontweight='bold')
    
    gens = data['generations']
    
    # --- Panel 1: Anchor Win Rate ---
    ax1 = axes[0]
    ax1.plot(gens, data['anchor_win_rates'], marker='o', color='#1f77b4',
             linewidth=2, label=f'Gen {anchor_gen} Win Rate')
    ax1.axhline(0.50, color='red', linestyle='--', alpha=0.5, label='50% (同等の強さ)')
    ax1.axhline(1.00, color='green', linestyle=':', alpha=0.3, label='100% (完全勝利)')
    ax1.fill_between(gens, data['anchor_win_rates'], 0.5, 
                     where=[wr >= 0.5 for wr in data['anchor_win_rates']],
                     alpha=0.15, color='blue')
    ax1.set_ylabel('Anchor Win Rate', fontsize=12)
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.set_title(f'最終モデル(Gen {anchor_gen})の勝率 vs 各世代\n'
                  '（右下がりで50%に近づく = 正しい学習曲線）', fontsize=12)
    
    # --- Panel 2: Outcome Breakdown ---
    ax2 = axes[1]
    total = data['total_games']
    first_rate = [fw / total for fw in data['first_player_wins']]
    second_rate = [sw / total for sw in data['second_player_wins']]
    draw_rate = [d / total for d in data['total_draws']]
    
    ax2.stackplot(gens, first_rate, second_rate, draw_rate,
                  labels=['First Player Wins', 'Second Player Wins', 'Draws'],
                  colors=['#d62728', '#2ca02c', '#cccccc'], alpha=0.7)
    ax2.set_ylabel('Proportion', fontsize=12)
    ax2.set_xlabel('Opponent Generation', fontsize=12)
    ax2.set_ylim(0, 1)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.set_title('Game Outcome Breakdown (全試合の先手/後手/引き分け比率)', fontsize=12)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"Elo analysis graph saved to {save_path}")


def main():
    game_name = f"{config.GAME}_{config.SIZE}"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_dir = os.path.join(base_dir, 'experiments', game_name)
    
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
    
    nnet_anchor = nn(g)
    nnet_target = nn(g)
    
    if not os.path.exists(checkpoint_dir):
        log.error(f"Directory {checkpoint_dir} does not exist.")
        return
    
    # チェックポイント検出
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, 'checkpoint_*.pth.tar'))
    iters = []
    for f in checkpoint_files:
        basename = os.path.basename(f)
        num_str = basename.replace('checkpoint_', '').replace('.pth.tar', '')
        if num_str.isdigit():
            iters.append(int(num_str))
    iters.sort()
    
    if len(iters) < 2:
        log.error("Need at least 2 checkpoints for analysis.")
        return
    
    # 最終モデルをアンカーとしてロード
    anchor_gen = iters[-1]
    anchor_file = f'checkpoint_{anchor_gen}.pth.tar'
    log.info(f"Loading anchor model: Gen {anchor_gen}")
    nnet_anchor.load_checkpoint(folder=checkpoint_dir, filename=anchor_file)
    
    # 評価対象の世代を選択（全部は時間がかかるので、EVAL_INTERVAL刻み）
    eval_gens = [i for i in iters if i < anchor_gen and i % config.EVAL_INTERVAL == 0]
    # Gen 0 も含める（初期ランダムモデルとの比較）
    if 0 in iters and 0 not in eval_gens:
        eval_gens.insert(0, 0)
    
    log.info(f"Anchor: Gen {anchor_gen}")
    log.info(f"Opponents: {len(eval_gens)} generations ({eval_gens[0]} - {eval_gens[-1]})")
    
    num_games = config.NUM_EVAL_GAMES
    num_sims = config.NUM_MCTS_SIMS
    board_size = g.n
    
    data = {
        'generations': [],
        'anchor_win_rates': [],
        'first_player_wins': [],
        'second_player_wins': [],
        'total_draws': [],
        'total_games': num_games,
    }
    
    for target_gen in eval_gens:
        target_file = f'checkpoint_{target_gen}.pth.tar'
        
        log.info(f"--- Gen {anchor_gen} vs Gen {target_gen} ---")
        
        try:
            nnet_target.load_checkpoint(folder=checkpoint_dir, filename=target_file)
        except Exception as e:
            log.error(f"Failed to load Gen {target_gen}: {e}")
            continue
        
        log.info(f"Playing {num_games} games...")
        results = evaluate_pair(g, nnet_anchor, nnet_target, num_games, num_sims, board_size)
        
        half = num_games // 2
        
        anchor_wins = results['anchor_wins_as_first'] + results['anchor_wins_as_second']
        target_wins = results['target_wins_as_first'] + results['target_wins_as_second']
        total_draws = results['draws_anchor_first'] + results['draws_anchor_second']
        
        first_wins = results['anchor_wins_as_first'] + results['target_wins_as_first']
        second_wins = results['anchor_wins_as_second'] + results['target_wins_as_second']
        
        win_rate = (anchor_wins + 0.5 * total_draws) / num_games if num_games > 0 else 0
        
        log.info(f"  Anchor as P1: W{results['anchor_wins_as_first']} L{results['target_wins_as_second']} D{results['draws_anchor_first']} / {half}")
        log.info(f"  Anchor as P2: W{results['anchor_wins_as_second']} L{results['target_wins_as_first']} D{results['draws_anchor_second']} / {num_games - half}")
        log.info(f"  Anchor Win Rate: {win_rate:.3f} | Draws: {total_draws}/{num_games} | 1st Wins: {first_wins} | 2nd Wins: {second_wins}")
        
        data['generations'].append(target_gen)
        data['anchor_win_rates'].append(win_rate)
        data['first_player_wins'].append(first_wins)
        data['second_player_wins'].append(second_wins)
        data['total_draws'].append(total_draws)
    
    if not data['generations']:
        log.error("No evaluations were performed.")
        return
    
    # グラフ出力
    save_path = os.path.join(checkpoint_dir, 'elo_analysis.png')
    plot_elo_analysis(data, anchor_gen, game_name, save_path)
    
    # サマリー
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info(f"  Anchor Model: Gen {anchor_gen}")
    log.info(f"  vs Gen {eval_gens[0]}: Win Rate {data['anchor_win_rates'][0]:.3f}")
    if len(data['anchor_win_rates']) > 1:
        log.info(f"  vs Gen {eval_gens[-1]}: Win Rate {data['anchor_win_rates'][-1]:.3f}")
    
    # 強さの向上を判定
    if data['anchor_win_rates'][0] > 0.7:
        log.info("  ✅ Final model is significantly stronger than early models.")
    else:
        log.warning("  ⚠ Final model is NOT significantly stronger than early models.")
    
    avg_draw = np.mean([d / num_games for d in data['total_draws']])
    log.info(f"  Average Draw Rate: {avg_draw:.1%}")
    if avg_draw > 0.5:
        log.warning("  ⚠ High draw rate. Model may not have discovered the winning strategy.")


if __name__ == "__main__":
    main()
