import os
import logging
import numpy as np
import matplotlib.pyplot as plt
from Arena import Arena
from MCTS import MCTS

log = logging.getLogger(__name__)

class SaturationDetector:
    def __init__(self, game, eval_interval=50, compare_gap=50, consecutive_count=5, num_eval_games=100, lower_bound=0.45, upper_bound=0.55):
        self.game = game
        self.eval_interval = eval_interval
        self.compare_gap = compare_gap
        self.consecutive_count = consecutive_count
        self.num_eval_games = num_eval_games
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        
        self.generations = []
        self.win_rates = []
        self.saturated = False
        self.saturation_gen = None

    def evaluate(self, coach, current_iteration):
        if current_iteration < self.compare_gap:
            return False
            
        if current_iteration % self.eval_interval != 0:
            return False
            
        log.info(f"--- Saturation Evaluation: Gen {current_iteration} vs Gen {current_iteration - self.compare_gap} ---")
        
        # Load the models
        past_model_file = coach.getCheckpointFile(current_iteration - self.compare_gap)
        if not os.path.exists(os.path.join(coach.args.checkpoint, past_model_file)):
            # If the exact gap model doesn't exist (e.g., rejected or not saved), we might try 'best.pth.tar' or skip
            log.warning(f"Model {past_model_file} not found. Skipping evaluation.")
            return False

        # nnet is the latest model
        past_net = coach.nnet.__class__(self.game)
        past_net.load_checkpoint(folder=coach.args.checkpoint, filename=past_model_file)
        
        try:
            import fast_mcts
        except ImportError:
            log.error("fast_mcts module not found. Cannot run parallel evaluation. Skipping.")
            return False
        
        import torch
        import numpy as np
        
        num_sims = coach.args.numMCTSSims
        board_size = self.game.n
        
        # Initialize ParallelArena: num_games, sims, size
        arena = fast_mcts.ParallelArena(self.num_eval_games, num_sims, board_size)
        
        log.info(f"Playing {self.num_eval_games} games in parallel (C++)...")
        
        # Dropout を無効化して確定的な評価にする（eval mode）
        # NNet.train() 後はモデルが学習モードのままなので、必ず eval() を呼ぶこと
        coach.nnet.nnet.eval()
        past_net.nnet.eval()
        
        # We need to process both models as long as arena is not finished
        while not arena.is_finished():
            # Model 1 (latest)
            boards_m1 = arena.get_states_to_evaluate(1)
            if boards_m1.shape[0] > 0:
                boards_tensor = torch.as_tensor(boards_m1, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
                
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                        pi_m1, v_m1 = coach.nnet.nnet(boards_tensor)
                    pi_m1 = torch.exp(pi_m1)
                
                arena.set_evaluations(1, pi_m1.cpu().numpy(), v_m1.cpu().numpy())
            
            # Model 2 (past)
            boards_m2 = arena.get_states_to_evaluate(2)
            if boards_m2.shape[0] > 0:
                boards_tensor = torch.as_tensor(boards_m2, dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
                
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                        pi_m2, v_m2 = past_net.nnet(boards_tensor)
                    pi_m2 = torch.exp(pi_m2)
                
                arena.set_evaluations(2, pi_m2.cpu().numpy(), v_m2.cpu().numpy())
                
        m1_wins_first, m2_wins_second, draws_first, m1_wins_second, m2_wins_first, draws_second = arena.get_results()
        
        # 評価が終わったら学習モードへ戻す（次の学習イテレーションのため）
        coach.nnet.nnet.train()
        
        nwins = m1_wins_first + m1_wins_second
        pwins = m2_wins_first + m2_wins_second
        draws = draws_first + draws_second
        
        # log detailed stats
        half = self.num_eval_games // 2
        log.info(f"Player 1 (First) wins: {m1_wins_first}/{half} | Player 2 (Second) wins: {m2_wins_second}/{half} | Draws: {draws_first}/{half}")
        log.info(f"Player 1 (Second) wins: {m1_wins_second}/{self.num_eval_games - half} | Player 2 (First) wins: {m2_wins_first}/{self.num_eval_games - half} | Draws: {draws_second}/{self.num_eval_games - half}")
        
        # Win rate of latest model (Draws count as 0.5 wins)
        win_rate = (nwins + 0.5 * draws) / float(nwins + pwins + draws) if (nwins + pwins + draws) > 0 else 0
        log.info(f"Evaluation Win Rate (Gen {current_iteration} vs Gen {current_iteration - self.compare_gap}): {win_rate:.3f}")
        
        self.generations.append(current_iteration)
        self.win_rates.append(win_rate)
        
        # Check for saturation
        if len(self.win_rates) >= self.consecutive_count:
            recent_win_rates = self.win_rates[-self.consecutive_count:]
            in_range = all(self.lower_bound <= wr <= self.upper_bound for wr in recent_win_rates)
            
            if in_range:
                # 飽和ストリークが実際にどこから始まったかを逆引きする
                # 上限・下限の両方を満たす世代まで遡る
                first_below_idx = len(self.win_rates) - self.consecutive_count
                for i in range(len(self.win_rates) - self.consecutive_count - 1, -1, -1):
                    if self.lower_bound <= self.win_rates[i] <= self.upper_bound:
                        first_below_idx = i
                    else:
                        break
                
                self.saturated = True
                self.saturation_gen = self.generations[first_below_idx]
                log.info(f"*** SATURATION REACHED at Generation {self.saturation_gen} ***")
                return True
                
        return False

    def plot_results(self, game_name, save_path):
        plt.figure(figsize=(10, 6))
        plt.plot(self.generations, self.win_rates, marker='o', linestyle='-', color='#1f77b4', label=f'Win Rate (vs {self.compare_gap}-gen prior)')
        
        plt.axhspan(self.lower_bound, self.upper_bound, color='gray', alpha=0.15, label=f'Saturation Range ({self.lower_bound*100}%-{self.upper_bound*100}%)')
        plt.axhline(0.50, color='red', linestyle='--', alpha=0.5, label='50% Win Rate')
        
        if self.saturated and self.saturation_gen is not None:
            plt.axvline(self.saturation_gen, color='green', linestyle='-.', linewidth=2, label=f'Saturation Point: Gen {self.saturation_gen}')
            
            try:
                sat_idx = self.generations.index(self.saturation_gen)
                sat_wr = self.win_rates[sat_idx]
                plt.scatter(self.saturation_gen, sat_wr, color='green', s=100, zorder=5)
                plt.annotate(f'Saturation\nGen {self.saturation_gen}\n({sat_wr*100:.1f}%)', 
                             xy=(self.saturation_gen, sat_wr),
                             xytext=(self.saturation_gen + self.eval_interval * 0.5, sat_wr - 0.15),
                             arrowprops=dict(facecolor='green', shrink=0.05, width=1.5, headwidth=6))
            except ValueError:
                pass
                
        plt.title(f'Learning Curve and Saturation Point Detection - {game_name}', fontsize=14, fontweight='bold')
        plt.xlabel('Generation', fontsize=12)
        plt.ylabel(f'Win Rate vs {self.compare_gap}-Gen Prior', fontsize=12)
        plt.ylim(-0.05, 1.05)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend(loc='best')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
