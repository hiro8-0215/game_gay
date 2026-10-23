"""Coach adapter that keeps fixed-v4 persistence and uses placement MCTS."""

from __future__ import annotations

import math

import numpy as np
import torch
from tqdm import tqdm

import crossgame_config as config
import Coach as _coach_module


# Coach reads protocol values through its module global.  Rebinding it in this
# dedicated process lets us reuse the already-validated persistence/replay code
# without modifying the source files hashed by existing Othello runs.
_coach_module.config = config


class Coach(_coach_module.Coach):
    def _collect_selfplay_positions(self, model_generation):
        try:
            import fast_placement
        except ImportError as exc:
            raise RuntimeError(
                "fast_placement is required; run: python setup_placement.py "
                "build_ext --inplace"
            ) from exc
        return self._collect_native(
            int(self.args.selfPlayPositions), model_generation, fast_placement
        )

    def _collect_native(self, target, model_generation, native):
        all_boards = []
        all_policies = []
        all_values = []
        generated = 0
        total_games = 0
        total_evaluations = 0
        average_positions_per_game = float(config.max_playable_moves())
        batch_index = 0
        rows, cols = self.game.getBoardSize()
        win_length = config.CONNECT4_WIN_LENGTH if config.GAME == "connect4" else 0
        self.nnet.nnet.eval()

        with tqdm(total=target, desc="Self Play Positions") as progress:
            while generated < target:
                remaining = target - generated
                batch_games = max(
                    1, math.ceil(remaining / max(1.0, average_positions_per_game))
                )
                batch_games = min(config.SELF_PLAY_PARALLEL_GAMES, batch_games)
                seed_base = (
                    config.SEED
                    + model_generation * 1_000_000
                    + batch_index * 10_000
                )
                engine = native.ParallelSelfPlay(
                    min(config.SELF_PLAY_PARALLEL_GAMES, batch_games),
                    batch_games,
                    self.args.numMCTSSims,
                    config.GAME,
                    rows,
                    cols,
                    win_length,
                    float(self.args.cpuct_init),
                    float(self.args.dirichletTotalConcentration),
                    float(self.args.dirichletEpsilon),
                    int(self.args.tempThreshold),
                    int(seed_base),
                )
                while not engine.is_finished():
                    boards = engine.get_states_to_evaluate()
                    if boards.shape[0] == 0:
                        continue
                    total_evaluations += int(boards.shape[0])
                    boards_t = torch.as_tensor(
                        boards, dtype=torch.float32, device=self.nnet.device
                    )
                    with torch.inference_mode(), torch.amp.autocast(
                        "cuda", enabled=self.nnet.device.type == "cuda"
                    ):
                        policies, values = self.nnet.nnet(boards_t)
                        policies = torch.exp(policies)
                    engine.set_evaluations(
                        policies.cpu().numpy(), values.cpu().numpy().reshape(-1)
                    )

                completed_games = int(engine.get_completed_games())
                if completed_games != batch_games:
                    raise RuntimeError(
                        f"Native self-play completed {completed_games} games; "
                        f"expected {batch_games}"
                    )
                boards, policies, values = engine.get_train_examples()
                boards = np.asarray(boards, dtype=np.float32)
                policies = np.asarray(policies, dtype=np.float32)
                values = np.asarray(values, dtype=np.float32)
                all_boards.append(boards)
                all_policies.append(policies)
                all_values.append(values)
                total_games += completed_games
                generated += len(boards)
                average_positions_per_game = generated / total_games
                progress.update(min(len(boards), max(0, target - progress.n)))
                batch_index += 1

        boards = np.concatenate(all_boards, axis=0)
        policies = np.concatenate(all_policies, axis=0)
        values = np.concatenate(all_values, axis=0)
        generated_examples = (boards, policies, values)
        used_examples = (boards[:target], policies[:target], values[:target])
        return used_examples, generated_examples, {
            "games": total_games,
            "nn_leaf_evaluations": total_evaluations,
        }

