"""Batched native self-play and paired evaluation for Kalah(4,4)/(6,4)."""

from __future__ import annotations

import math

import numpy as np
import torch

import config
from Coach import Coach
from evaluation import EvaluationResult
from replay_buffer import ReplayBuffer


def _backend():
    try:
        import fast_mancala
    except ImportError as exc:
        raise RuntimeError(
            "fast_mancala is required; run: "
            "python setup_mancala.py build_ext --inplace"
        ) from exc
    return fast_mancala


def _batched_inference(wrapper, boards):
    boards_t = torch.as_tensor(
        boards,
        dtype=torch.float32,
        device=wrapper.device,
    )
    wrapper.nnet.eval()
    with torch.inference_mode(), torch.amp.autocast(
        "cuda",
        enabled=wrapper.device.type == "cuda",
    ):
        policies, values = wrapper.nnet(boards_t)
        policies = torch.exp(policies)
    return (
        policies.float().cpu().numpy(),
        values.float().cpu().numpy().reshape(-1),
    )


class MancalaCoach(Coach):
    """Use the native engine without changing the shared Othello Coach."""

    def __init__(self, game, nnet, args, evaluator=None):
        super().__init__(game, nnet, args, evaluator=evaluator)
        # Mancala's Python board is a flat vector, while the neural/native
        # representation deliberately includes a leading plane dimension.
        # The shared Coach derives its replay shape from getInitBoard(), which
        # is correct for Othello but would reject native Kalah examples shaped
        # (N, 1, 2*pits+2).  Keep the Othello source immutable and replace only
        # this isolated Mancala replay store with the declared board shape.
        self.replay_buffer = ReplayBuffer(
            self.args.maxlenOfQueue,
            self.game.getBoardSize(),
            self.game.getActionSize(),
        )

    def _collect_selfplay_positions(self, model_generation):
        backend = _backend()
        target = int(self.args.selfPlayPositions)
        all_boards = []
        all_policies = []
        all_values = []
        generated = 0
        total_games = 0
        total_evaluations = 0
        average_positions_per_game = float(config.max_playable_moves())
        batch_index = 0
        self.nnet.nnet.eval()

        from tqdm import tqdm

        with tqdm(total=target, desc="Self Play Positions") as progress:
            while generated < target:
                remaining = target - generated
                batch_games = max(
                    1,
                    math.ceil(remaining / max(1.0, average_positions_per_game)),
                )
                parallel_games = min(
                    int(config.SELF_PLAY_PARALLEL_GAMES),
                    batch_games,
                )
                seed_base = (
                    config.SEED
                    + model_generation * 1_000_000
                    + batch_index * 10_000
                )
                engine = backend.ParallelSelfPlay(
                    parallel_games,
                    batch_games,
                    int(self.args.numMCTSSims),
                    int(self.game.n),
                    float(self.args.cpuct_base),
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
                    policies, values = _batched_inference(self.nnet, boards)
                    engine.set_evaluations(policies, values)

                completed_games = int(engine.get_completed_games())
                if completed_games != batch_games:
                    raise RuntimeError(
                        "Native Mancala self-play completed "
                        f"{completed_games} games; expected {batch_games}"
                    )
                boards, policies, values = engine.get_train_examples()
                boards = np.asarray(boards, dtype=np.float32)
                policies = np.asarray(policies, dtype=np.float32)
                values = np.asarray(values, dtype=np.float32)
                all_boards.append(boards)
                all_policies.append(policies)
                all_values.append(values)
                total_games += completed_games
                total_evaluations += int(engine.get_evaluation_count())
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


def evaluate_pair(
    game,
    model1,
    model2,
    num_games=None,
    num_sims=None,
    seed=None,
    opening_random_moves=None,
):
    """Native equivalent of ``evaluation.evaluate_pair`` for Mancala."""
    backend = _backend()
    num_games = config.NUM_EVAL_GAMES if num_games is None else int(num_games)
    num_sims = config.NUM_MCTS_SIMS if num_sims is None else int(num_sims)
    seed = config.SEED + 9_000_000 if seed is None else int(seed)
    opening_random_moves = (
        config.EVAL_OPENING_RANDOM_MOVES
        if opening_random_moves is None
        else int(opening_random_moves)
    )
    if num_games <= 0 or num_games % 2:
        raise ValueError("Paired evaluation requires a positive even game count")
    if opening_random_moves < 0:
        raise ValueError("opening_random_moves cannot be negative")

    arena = backend.ParallelArena(
        num_games,
        num_sims,
        int(game.n),
        float(config.CPUCT_BASE),
        float(config.CPUCT_INIT),
        seed,
        opening_random_moves,
    )
    while not arena.is_finished():
        for model_id, wrapper in ((1, model1), (2, model2)):
            boards = arena.get_states_to_evaluate(model_id)
            if boards.shape[0] == 0:
                continue
            policies, values = _batched_inference(wrapper, boards)
            arena.set_evaluations(model_id, policies, values)

    counts = tuple(map(int, arena.get_results()))
    game_results = np.asarray(arena.get_game_results(), dtype=np.int32)
    half = num_games // 2
    pair_scores = []
    for pair_index in range(half):
        first = int(game_results[pair_index])
        second = int(game_results[pair_index + half])
        first_score = 1.0 if first == 1 else (0.5 if first == 2 else 0.0)
        second_score = 1.0 if second == -1 else (0.5 if second == 2 else 0.0)
        pair_scores.append((first_score + second_score) / 2.0)
    result = EvaluationResult(*counts, pair_scores=tuple(pair_scores))
    if result.total != num_games:
        raise RuntimeError(
            f"Native Mancala evaluation lost results: "
            f"expected {num_games}, received {result.total}"
        )
    return result
