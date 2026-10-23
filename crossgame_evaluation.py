"""Native paired fixed-v4 evaluation for Connect Four and Hex."""

from __future__ import annotations

import numpy as np
import torch

import crossgame_config as config
from evaluation import EvaluationResult


def evaluate_pair(
    game,
    model1,
    model2,
    num_games=None,
    num_sims=None,
    seed=None,
    opening_random_moves=None,
):
    import fast_placement

    num_games = config.NUM_EVAL_GAMES if num_games is None else int(num_games)
    num_sims = config.NUM_MCTS_SIMS if num_sims is None else int(num_sims)
    seed = config.SEED + 9_000_000 if seed is None else int(seed)
    opening_random_moves = (
        config.EVAL_OPENING_RANDOM_MOVES
        if opening_random_moves is None
        else int(opening_random_moves)
    )
    if num_games <= 0 or num_games % 2:
        raise ValueError("Paired evaluation requires a positive even number of games")
    if opening_random_moves < 0:
        raise ValueError("opening_random_moves cannot be negative")

    rows, cols = game.getBoardSize()
    win_length = config.CONNECT4_WIN_LENGTH if config.GAME == "connect4" else 0
    arena = fast_placement.ParallelArena(
        num_games,
        num_sims,
        config.GAME,
        rows,
        cols,
        win_length,
        float(config.CPUCT_INIT),
        seed,
        opening_random_moves,
    )
    model1.nnet.eval()
    model2.nnet.eval()
    while not arena.is_finished():
        for model_id, wrapper in ((1, model1), (2, model2)):
            boards = arena.get_states_to_evaluate(model_id)
            if boards.shape[0] == 0:
                continue
            boards_t = torch.as_tensor(
                boards, dtype=torch.float32, device=wrapper.device
            )
            with torch.inference_mode(), torch.amp.autocast(
                "cuda", enabled=wrapper.device.type == "cuda"
            ):
                policies, values = wrapper.nnet(boards_t)
                policies = torch.exp(policies)
            arena.set_evaluations(
                model_id,
                policies.cpu().numpy(),
                values.cpu().numpy().reshape(-1),
            )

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
            f"Evaluation lost results: expected {num_games}, received {result.total}"
        )
    return result

