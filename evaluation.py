"""Shared, paired and deterministic model-evaluation protocol."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import config
from MCTS import MCTS
from utils import dotdict


@dataclass(frozen=True)
class EvaluationResult:
    model1_wins_first: int
    model2_wins_second: int
    draws_first: int
    model1_wins_second: int
    model2_wins_first: int
    draws_second: int
    pair_scores: tuple[float, ...] = ()

    @property
    def total(self):
        return sum(self.as_tuple())

    @property
    def model1_wins(self):
        return self.model1_wins_first + self.model1_wins_second

    @property
    def model2_wins(self):
        return self.model2_wins_first + self.model2_wins_second

    @property
    def draws(self):
        return self.draws_first + self.draws_second

    @property
    def score_rate(self):
        return (self.model1_wins + 0.5 * self.draws) / self.total

    def as_tuple(self):
        return (
            self.model1_wins_first,
            self.model2_wins_second,
            self.draws_first,
            self.model1_wins_second,
            self.model2_wins_first,
            self.draws_second,
        )

    def as_dict(self):
        return {
            "model1_wins_first": self.model1_wins_first,
            "model2_wins_second": self.model2_wins_second,
            "draws_first": self.draws_first,
            "model1_wins_second": self.model1_wins_second,
            "model2_wins_first": self.model2_wins_first,
            "draws_second": self.draws_second,
            "model1_wins": self.model1_wins,
            "model2_wins": self.model2_wins,
            "draws": self.draws,
            "total": self.total,
            "score_rate": self.score_rate,
            "pair_scores": list(self.pair_scores),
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
    num_games = config.NUM_EVAL_GAMES if num_games is None else int(num_games)
    num_sims = config.NUM_MCTS_SIMS if num_sims is None else int(num_sims)
    seed = config.SEED + 9_000_000 if seed is None else int(seed)
    opening_random_moves = (
        config.EVAL_OPENING_RANDOM_MOVES
        if opening_random_moves is None
        else int(opening_random_moves)
    )
    if opening_random_moves < 0:
        raise ValueError("opening_random_moves cannot be negative")
    if num_games % 2:
        raise ValueError("Paired evaluation requires an even number of games")
    if config.GAME == "othello":
        result = _evaluate_othello_cpp(
            game, model1, model2, num_games, num_sims, seed, opening_random_moves
        )
    else:
        result = _evaluate_python_paired(
            game, model1, model2, num_games, num_sims, seed, opening_random_moves
        )
    if result.total != num_games:
        raise RuntimeError(f"Evaluation lost results: expected {num_games}, received {result.total}")
    return result


def _evaluate_othello_cpp(
    game, model1, model2, num_games, num_sims, seed, opening_random_moves
):
    import fast_mcts

    arena = fast_mcts.ParallelArena(
        num_games,
        num_sims,
        game.n,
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
            boards_t = torch.as_tensor(boards, dtype=torch.float32, device=wrapper.device)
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
    return EvaluationResult(*counts, pair_scores=tuple(pair_scores))


def _evaluation_args(num_sims):
    return dotdict({
        "numMCTSSims": num_sims,
        "cpuct_base": config.CPUCT_BASE,
        "cpuct_init": config.CPUCT_INIT,
        "dirichletTotalConcentration": config.DIRICHLET_TOTAL_CONCENTRATION,
        "dirichletEpsilon": 0.0,
    })


def _random_opening(game, moves, seed):
    rng = np.random.default_rng(seed)
    board = game.getInitBoard()
    player = 1
    for _ in range(moves):
        if game.getGameEnded(board, player) != 0:
            break
        canonical = game.getCanonicalForm(board, player)
        valid = np.flatnonzero(game.getValidMoves(canonical, 1))
        action = int(rng.choice(valid))
        board, player = game.getNextState(board, player, action)
    return np.asarray(board).copy(), player


def _play_from_state(game, model_for_first, model_for_second, board, player, num_sims):
    mcts_first = MCTS(game, model_for_first, _evaluation_args(num_sims))
    mcts_second = MCTS(game, model_for_second, _evaluation_args(num_sims))
    board = np.asarray(board).copy()
    while game.getGameEnded(board, player) == 0:
        canonical = game.getCanonicalForm(board, player)
        mcts = mcts_first if player == 1 else mcts_second
        policy = mcts.getActionProb(canonical, temp=0)
        action = int(np.argmax(policy))
        board, player = game.getNextState(board, player, action)
    return player * game.getGameEnded(board, player)


def _evaluate_python_paired(
    game, model1, model2, num_games, num_sims, seed, opening_random_moves
):
    counts = [0, 0, 0, 0, 0, 0]
    pair_scores = []
    half = num_games // 2
    for pair_index in range(half):
        board, player = _random_opening(
            game,
            opening_random_moves,
            seed + pair_index,
        )
        first_result = _play_from_state(game, model1, model2, board, player, num_sims)
        if first_result == 1:
            counts[0] += 1
        elif first_result == -1:
            counts[1] += 1
        else:
            counts[2] += 1

        second_result = _play_from_state(game, model2, model1, board, player, num_sims)
        if second_result == 1:
            counts[4] += 1
        elif second_result == -1:
            counts[3] += 1
        else:
            counts[5] += 1
        first_score = 1.0 if first_result > 0.5 else (0.0 if first_result < -0.5 else 0.5)
        second_score = 1.0 if second_result < -0.5 else (0.0 if second_result > 0.5 else 0.5)
        pair_scores.append((first_score + second_score) / 2.0)
    return EvaluationResult(*counts, pair_scores=tuple(pair_scores))
