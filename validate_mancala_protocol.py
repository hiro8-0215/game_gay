"""Fast pre-flight validation for native mancala-v1."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from mancala_protocol import (
    INITIAL_STONES_PER_PIT,
    KNOWN_OPTIMAL_OUTCOME,
    KNOWN_OPTIMAL_SCORE_MARGINS,
    MAX_GENERATION,
    OTHELLO_REFERENCE_PARAMETERS,
    PIT_COUNTS,
    PUBLISHED_PERFECT_GAMES,
    STATE_SPACE_COMPLEXITIES,
    apply,
    mancala_parameter_count,
    total_stones,
)


config = apply()

import fast_mancala
from MCTS import MCTS
from mancala.MancalaGame import MancalaGame
from mancala.pytorch.MancalaNNet import MancalaNNet
from mancala_native import MancalaCoach, evaluate_pair as evaluate_native_pair
from mancala_saturator import MancalaSaturationDetector
from replay_buffer import ReplayBuffer
from utils import dotdict


class UniformNet:
    def __init__(self, game):
        self.game = game

    def predict(self, board):
        valid = self.game.getValidMoves(board, 1).astype(np.float64)
        return valid / valid.sum(), np.asarray([0.0], dtype=np.float32)


class UniformTorchModel(torch.nn.Module):
    def __init__(self, action_size):
        super().__init__()
        self.action_size = action_size

    def forward(self, boards):
        batch = boards.shape[0]
        logits = torch.zeros((batch, self.action_size), device=boards.device)
        values = torch.zeros((batch, 1), device=boards.device)
        return torch.log_softmax(logits, dim=1), values


class UniformNativeWrapper(UniformNet):
    def __init__(self, game):
        super().__init__(game)
        self.device = torch.device("cpu")
        self.nnet = UniformTorchModel(game.getActionSize())


def _validate_random_games(game):
    rng = np.random.default_rng(24_680)
    extra_turns = 0
    max_moves = 0
    for _ in range(300):
        board = game.getInitBoard()
        player = 1
        moves = 0
        while game.getGameEnded(board, player) == 0:
            canonical = game.getCanonicalForm(board, player)
            valid = np.flatnonzero(game.getValidMoves(canonical, 1))
            action = int(rng.choice(valid))
            previous_player = player
            board, player = game.getNextState(board, player, action)
            extra_turns += int(player == previous_player)
            moves += 1
            assert int(np.sum(board)) == total_stones(game.n)
            assert moves < 1_000
        assert game.getGameEnded(board, player) in {1, -1, 1e-4}
        max_moves = max(max_moves, moves)
    assert extra_turns > 0
    return max_moves, extra_turns


def _validate_canonical_transitions(game):
    rng = np.random.default_rng(13_579)
    board = game.getInitBoard()
    player = 1
    checked = 0
    while game.getGameEnded(board, player) == 0 and checked < 100:
        canonical = game.getCanonicalForm(board, player)
        valid = np.flatnonzero(game.getValidMoves(canonical, 1))
        action = int(rng.choice(valid))

        canonical_next, canonical_player = game.getNextState(
            canonical, 1, action
        )
        absolute_next, absolute_player = game.getNextState(
            board, player, action
        )
        expected = game.getCanonicalForm(absolute_next, absolute_player)
        actual = game.getCanonicalForm(canonical_next, canonical_player)
        assert np.array_equal(actual, expected)
        board, player = absolute_next, absolute_player
        checked += 1
    assert checked > 0


def _native_result(python_result):
    if abs(float(python_result)) < 1e-3:
        return 2
    return int(python_result)


def _validate_native_rules(game):
    assert np.array_equal(
        np.asarray(fast_mancala.initial_board(game.n), dtype=np.int32),
        game.getInitBoard(),
    )
    rng = np.random.default_rng(97_531)
    transitions = 0
    extra_turns = 0
    for _ in range(500):
        board = game.getInitBoard()
        player = 1
        while game.getGameEnded(board, player) == 0:
            native_valid = np.asarray(
                fast_mancala.valid_moves(board.tolist(), player, game.n),
                dtype=np.int32,
            )
            python_valid = game.getValidMoves(board, player)
            assert np.array_equal(native_valid, python_valid)
            native_canonical = np.asarray(
                fast_mancala.canonical_form(board.tolist(), player, game.n),
                dtype=np.int32,
            )
            assert np.array_equal(
                native_canonical,
                game.getCanonicalForm(board, player),
            )
            action = int(rng.choice(np.flatnonzero(python_valid)))
            python_next, python_player = game.getNextState(
                board,
                player,
                action,
            )
            native_next, native_player = fast_mancala.next_state(
                board.tolist(),
                player,
                action,
                game.n,
            )
            assert np.array_equal(
                np.asarray(native_next, dtype=np.int32),
                python_next,
            )
            assert int(native_player) == python_player
            extra_turns += int(python_player == player)
            board, player = python_next, python_player
            transitions += 1
        assert fast_mancala.game_ended(board.tolist(), player, game.n) == _native_result(
            game.getGameEnded(board, player)
        )
    assert transitions > 1_000 and extra_turns > 0
    return transitions, extra_turns


def _validate_mcts(game):
    args = dotdict({
        "numMCTSSims": 8,
        "dirichletTotalConcentration": config.DIRICHLET_TOTAL_CONCENTRATION,
        "dirichletEpsilon": config.DIRICHLET_EPSILON,
        "cpuct_base": config.CPUCT_BASE,
        "cpuct_init": config.CPUCT_INIT,
    })
    policy = MCTS(game, UniformNet(game), args).getActionProb(
        game.getInitBoard(), temp=1
    )
    assert np.isclose(sum(policy), 1.0)
    assert np.all(np.asarray(policy) >= 0)


def _run_native_selfplay(game, seed):
    engine = fast_mancala.ParallelSelfPlay(
        4,
        4,
        8,
        game.n,
        config.CPUCT_BASE,
        config.CPUCT_INIT,
        config.DIRICHLET_TOTAL_CONCENTRATION,
        0.0,
        config.temperature_threshold(),
        seed,
    )
    while not engine.is_finished():
        boards = engine.get_states_to_evaluate()
        if boards.shape[0] == 0:
            continue
        policies = np.full(
            (boards.shape[0], game.getActionSize()),
            1.0 / game.getActionSize(),
            dtype=np.float32,
        )
        values = np.zeros(boards.shape[0], dtype=np.float32)
        engine.set_evaluations(policies, values)
    assert engine.get_completed_games() == 4
    assert engine.get_evaluation_count() > 0
    return tuple(np.asarray(array) for array in engine.get_train_examples())


def _validate_native_search(game):
    first = _run_native_selfplay(game, 54_321)
    second = _run_native_selfplay(game, 54_321)
    for first_array, second_array in zip(first, second):
        assert np.array_equal(first_array, second_array)
    boards, policies, values = first
    assert boards.shape[1:] == game.getBoardSize()
    assert policies.shape == (len(boards), game.getActionSize())
    assert values.shape == (len(boards),)
    assert np.allclose(policies.sum(axis=1), 1.0)
    assert set(np.unique(values)).issubset({-1.0, 0.0, 1.0})

    replay = ReplayBuffer(1_000, game.getBoardSize(), game.getActionSize())
    replay.extend(boards, policies, values)
    replay_boards, replay_policies, replay_values = replay.chronological_arrays()
    assert np.array_equal(replay_boards, boards)
    assert np.array_equal(replay_policies, policies)
    assert np.array_equal(replay_values, values)

    python_args = dotdict({
        "numMCTSSims": 8,
        "dirichletTotalConcentration": config.DIRICHLET_TOTAL_CONCENTRATION,
        "dirichletEpsilon": 0.0,
        "cpuct_base": config.CPUCT_BASE,
        "cpuct_init": config.CPUCT_INIT,
    })
    python_policy = MCTS(game, UniformNet(game), python_args).getActionProb(
        game.getInitBoard(),
        temp=1,
    )
    assert np.allclose(policies[0], python_policy, atol=1e-7)


def _validate_native_arena(game):
    first_model = UniformNativeWrapper(game)
    second_model = UniformNativeWrapper(game)
    arguments = {
        "num_games": 4,
        "num_sims": 8,
        "seed": 73_991,
        "opening_random_moves": 2,
    }
    first = evaluate_native_pair(game, first_model, second_model, **arguments)
    second = evaluate_native_pair(game, first_model, second_model, **arguments)
    assert first.as_dict() == second.as_dict()
    assert first.total == 4 and len(first.pair_scores) == 2


def _validate_native_coach_bridge(game):
    coach_args = dotdict({
        "selfPlayPositions": 8,
        "numMCTSSims": 4,
        "maxlenOfQueue": 1_000,
        "checkpoint": "unused-validation-checkpoint",
        "cpuct_base": config.CPUCT_BASE,
        "cpuct_init": config.CPUCT_INIT,
        "dirichletTotalConcentration": config.DIRICHLET_TOTAL_CONCENTRATION,
        "dirichletEpsilon": config.DIRICHLET_EPSILON,
        "tempThreshold": config.temperature_threshold(),
    })
    coach = MancalaCoach(
        game,
        UniformNativeWrapper(game),
        coach_args,
    )
    assert coach.replay_buffer.board_shape == game.getBoardSize()
    used, generated, stats = coach._collect_selfplay_positions(0)
    assert used[0].shape == (8, *game.getBoardSize())
    assert used[1].shape == (8, game.getActionSize()) and used[2].shape == (8,)
    assert generated[0].shape[1:] == game.getBoardSize()
    assert len(generated[0]) >= len(used[0])
    assert stats["games"] >= 1 and stats["nn_leaf_evaluations"] > 0

    replay = ReplayBuffer(1_000, game.getBoardSize(), game.getActionSize())
    replay.extend(*used)
    assert len(replay) == 8


def _validate_published_perfect_game(game):
    """Replay the selected Kalah perfect game published in Table 9.

    Digits without a dash are consecutive extra-turn moves by the same player;
    a dash changes the player.  Both registered variants are first-player wins.
    """
    notation = PUBLISHED_PERFECT_GAMES[game.n]
    expected_margin = KNOWN_OPTIMAL_SCORE_MARGINS[game.n]
    groups = notation.split("-")
    board = game.getInitBoard()
    player = 1
    for group_index, group in enumerate(groups):
        group_player = player
        for move_index, move in enumerate(group):
            action = int(move)
            canonical = game.getCanonicalForm(board, player)
            assert game.getValidMoves(canonical, 1)[action] == 1
            board, next_player = game.getNextState(board, player, action)
            terminal = game.getGameEnded(board, next_player) != 0
            if not terminal:
                if move_index < len(group) - 1:
                    assert next_player == group_player
                else:
                    assert next_player == -group_player
            player = next_player
        if group_index < len(groups) - 1:
            assert player == -group_player
    assert game.getGameEnded(board, player) != 0
    first_margin = int(board[game.n] - board[2 * game.n + 1])
    assert first_margin == expected_margin
    native_board = np.asarray(fast_mancala.initial_board(game.n), dtype=np.int32)
    native_player = 1
    for group in groups:
        group_player = native_player
        for move_index, move in enumerate(group):
            native_board_raw, next_player = fast_mancala.next_state(
                native_board.tolist(),
                native_player,
                int(move),
                game.n,
            )
            native_board = np.asarray(native_board_raw, dtype=np.int32)
            terminal = fast_mancala.game_ended(
                native_board.tolist(),
                int(next_player),
                game.n,
            ) != 0
            if not terminal:
                if move_index < len(group) - 1:
                    assert int(next_player) == group_player
                else:
                    assert int(next_player) == -group_player
            native_player = int(next_player)
    assert np.array_equal(native_board, board)
    assert int(native_board[game.n] - native_board[2 * game.n + 1]) == expected_margin


def _validate_saturation_gate(game):
    detector = MancalaSaturationDetector(
        game,
        eval_interval=5,
        compare_gap=10,
        consecutive_count=5,
        num_eval_games=1_000,
        lower_bound=0.45,
        upper_bound=0.55,
    )
    detector.records = [
        {
            "generation": generation,
            "confidence_low": 0.46,
            "confidence_high": 0.54,
            "baseline_score_rate": 0.51,
            "baseline_confidence_low": 0.47,
            "baseline_confidence_high": 0.55,
            "baseline_role": "diagnostic_not_saturation_gate",
            "known_outcome_match": True,
        }
        for generation in (10, 15, 20, 25, 30)
    ]
    detector._recompute_saturation()
    assert detector.saturated
    assert detector.saturation_onset_generation == 10
    assert detector.saturation_confirmation_generation == 30

    detector.records[-1]["known_outcome_match"] = False
    detector._recompute_saturation()
    assert not detector.saturated


def main():
    assert config.GAME == "mancala" and config.SIZE in PIT_COUNTS
    assert config.NUM_MCTS_SIMS == 200
    assert config.SELF_PLAY_POSITIONS == 25_000
    assert config.TRAIN_STEPS == 1_000
    assert config.BATCH_SIZE == 512
    assert config.MAXLEN_QUEUE == 1_000_000
    assert config.checkpoint_interval() == 5
    assert config.EVAL_INTERVAL == 5 and config.COMPARE_GAP == 10
    assert config.NUM_EVAL_GAMES == 1_000
    assert config.SELF_PLAY_PARALLEL_GAMES == 128
    assert config.temperature_threshold() == 4 * config.SIZE
    assert MAX_GENERATION == 200
    assert config.known_optimal_outcome() == KNOWN_OPTIMAL_OUTCOME
    assert config.REQUIRE_KNOWN_OUTCOME_GATE
    assert not config.ONLINE_EVALUATION
    source_hash = hashlib.sha256(
        (Path(__file__).resolve().parent / "mancala_mcts.cpp").read_bytes()
    ).hexdigest()
    assert fast_mancala.source_sha256 == source_hash
    assert fast_mancala.openmp_enabled

    game = MancalaGame(config.SIZE)
    args = dotdict({
        "num_channels": config.MODEL_CHANNELS,
        "num_res_blocks": config.RESIDUAL_BLOCKS,
        "value_head_hidden": config.VALUE_HEAD_HIDDEN,
    })
    model = MancalaNNet(game, args)
    actual_parameters = sum(parameter.numel() for parameter in model.parameters())
    assert actual_parameters == mancala_parameter_count(config.SIZE)
    relative_difference = actual_parameters / OTHELLO_REFERENCE_PARAMETERS - 1.0
    assert abs(relative_difference) < 0.02
    with torch.inference_mode():
        policy, value = model(torch.zeros(2, *game.getBoardSize()))
    assert policy.shape == (2, game.getActionSize()) and value.shape == (2, 1)

    max_moves, extra_turns = _validate_random_games(game)
    _validate_canonical_transitions(game)
    _validate_mcts(game)
    native_transitions, native_extra_turns = _validate_native_rules(game)
    _validate_native_search(game)
    _validate_native_arena(game)
    _validate_native_coach_bridge(game)
    _validate_published_perfect_game(game)
    _validate_saturation_gate(game)

    protocol = config.protocol_dict()
    assert protocol["cross_game_quantitative_pooling"] is False
    assert protocol["mancala_baseline_role"] == "diagnostic_not_saturation_gate"
    assert "mancala_baseline_score_ci_lower_bound" not in protocol
    assert protocol["self_play_backend"] == "parallel_native_kalah_mcts_batched_nn"
    assert protocol["evaluation_backend"] == "parallel_native_kalah_arena_batched_nn"
    assert protocol["known_optimal_outcome"] == "first_player_win"
    assert protocol["known_optimal_score_margin"] == KNOWN_OPTIMAL_SCORE_MARGINS[config.SIZE]
    assert protocol["published_perfect_game"] == PUBLISHED_PERFECT_GAMES[config.SIZE]
    assert protocol["literature_state_space_complexity"] == STATE_SPACE_COMPLEXITIES[config.SIZE]
    assert protocol["input_normalization"] == f"stone_count_divided_by_{total_stones(config.SIZE)}"
    assert protocol["evaluation_timing"] == "post_training_only_to_avoid_optional_stopping"
    print(f"Mancala Kalah({config.SIZE},{INITIAL_STONES_PER_PIT}) protocol validation passed")
    print("Trainable parameters:", actual_parameters)
    print("Othello reference parameters:", OTHELLO_REFERENCE_PARAMETERS)
    print("Relative parameter difference:", f"{relative_difference:.3%}")
    print("Random-game max moves / extra turns:", max_moves, "/", extra_turns)
    print(
        "Native/Python transitions and extra turns:",
        native_transitions,
        "/",
        native_extra_turns,
    )
    print(
        "Published perfect game and minimax margin "
        f"+{KNOWN_OPTIMAL_SCORE_MARGINS[config.SIZE]}: passed"
    )
    print("Native rules, deterministic MCTS, Othello-aligned saturation and Gen0 diagnostic: passed")


if __name__ == "__main__":
    main()
