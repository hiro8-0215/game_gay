"""Pre-flight validation for Connect Four/Hex fixed-v4 experiments."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

_saved_crossgame_environment = {
    name: os.environ.pop(name)
    for name in tuple(os.environ)
    if name.startswith("CG_")
}
try:
    import crossgame_config as config
    import config as reference
finally:
    os.environ.update(_saved_crossgame_environment)
from connect4.FixedConnect4Game import FixedConnect4Game
from crossgame_nnet import NNetWrapper
from hex.HexGame import HexGame


def _assert_reference_budget():
    names = (
        "SELF_PLAY_POSITIONS", "SELF_PLAY_PARALLEL_GAMES", "NUM_MCTS_SIMS",
        "MODEL_CHANNELS", "RESIDUAL_BLOCKS", "VALUE_HEAD_HIDDEN",
        "TRAIN_STEPS", "BATCH_SIZE", "LEARNING_RATE", "MOMENTUM",
        "WEIGHT_DECAY", "LR_GAMMA", "MAXLEN_QUEUE", "CPUCT_BASE",
        "CPUCT_INIT", "DIRICHLET_EPSILON", "DIRICHLET_TOTAL_CONCENTRATION",
        "TEMPERATURE_FRACTION", "EVAL_INTERVAL", "COMPARE_GAP",
        "NUM_EVAL_GAMES", "EVAL_OPENING_RANDOM_MOVES",
        "SATURATION_CONSECUTIVE", "SATURATION_LOWER", "SATURATION_UPPER",
        "CONFIDENCE_Z",
    )
    for name in names:
        assert getattr(config, name) == getattr(reference, name), name
    assert config.LR_MILESTONE_UPDATES == reference.LR_MILESTONE_UPDATES


def _native_module(base_dir):
    import fast_placement

    source = base_dir / "placement_mcts.cpp"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert fast_placement.source_sha256 == source_hash, (
        "fast_placement is stale; rebuild with setup_placement.py"
    )
    assert fast_placement.openmp_enabled, "fast_placement must be built with OpenMP"
    return fast_placement


def _conditions():
    yield "connect4", FixedConnect4Game(), 6, 7, 4
    for size in (4, 6, 8):
        yield "hex", HexGame(size), size, size, 0


def _assert_python_native_parity(native):
    for name, game, rows, cols, win_length in _conditions():
        native_game = native.NativeGame(name, rows, cols, win_length)
        rng = np.random.default_rng(1000 + rows)
        for episode in range(25):
            board = game.getInitBoard()
            native_board = native_game.initial_board()
            player = 1
            assert np.array_equal(np.asarray(native_board).reshape(rows, cols), board)
            for _ in range(rows * cols + 1):
                python_valid = np.asarray(game.getValidMoves(board, player), dtype=np.int8)
                native_valid = np.asarray(
                    native_game.valid_moves(native_board, player), dtype=np.int8
                )
                assert np.array_equal(python_valid, native_valid), (name, rows, "valid")
                python_result = game.getGameEnded(board, player)
                native_result = native_game.game_ended(native_board, player)
                normalized_python = 2 if 0 < abs(float(python_result)) < 1e-3 else python_result
                assert normalized_python == native_result, (name, rows, "terminal")
                python_canonical = game.getCanonicalForm(board, player)
                native_canonical = np.asarray(
                    native_game.canonical(native_board, player), dtype=np.int8
                ).reshape(rows, cols)
                assert np.array_equal(python_canonical, native_canonical), (
                    name, rows, "canonical"
                )
                if python_result != 0:
                    break
                action = int(rng.choice(np.flatnonzero(python_valid)))
                board, next_player = game.getNextState(board, player, action)
                native_board, native_player = native_game.next_state(
                    native_board, player, action
                )
                assert next_player == native_player
                assert np.array_equal(
                    board, np.asarray(native_board, dtype=np.int8).reshape(rows, cols)
                ), (name, rows, "next")
                player = next_player
            else:
                raise AssertionError(f"{name} {rows}x{cols} did not terminate")


def _assert_rule_examples():
    connect4 = FixedConnect4Game()
    board = connect4.getInitBoard()
    board[5, 0:4] = 1
    assert connect4.getGameEnded(board, 1) == 1
    assert connect4.getGameEnded(board, -1) == -1

    for size in (4, 6, 8):
        game = HexGame(size)
        board = game.getInitBoard()
        board[:, 1] = 1
        assert game.getGameEnded(board, 1) == 1
        symmetries = game.getSymmetries(
            board, np.arange(game.getActionSize(), dtype=np.float32)
        )
        assert len(symmetries) == 2
        assert all(game.getGameEnded(symmetry_board, 1) == 1 for symmetry_board, _ in symmetries)
        board = game.getInitBoard()
        board[1, :] = -1
        assert game.getGameEnded(board, -1) == 1
        canonical = game.getCanonicalForm(board, -1)
        assert game.getGameEnded(canonical, 1) == 1


def _assert_network_shapes():
    original_game, original_size = config.GAME, config.SIZE
    parameter_counts = set()
    try:
        for game_name, game, _, _, _ in _conditions():
            config.GAME = game_name
            config.SIZE = 7 if game_name == "connect4" else game.n
            wrapper = NNetWrapper(game)
            parameter_counts.add(sum(parameter.numel() for parameter in wrapper.nnet.parameters()))
            rows, cols = game.getBoardSize()
            batch = torch.zeros((2, rows, cols), device=wrapper.device)
            wrapper.nnet.eval()
            with torch.inference_mode():
                policy, value = wrapper.nnet(batch)
            assert policy.shape == (2, game.getActionSize())
            assert value.shape == (2, 1)
            assert torch.allclose(
                torch.exp(policy).sum(dim=1),
                torch.ones(2, device=wrapper.device),
                atol=1e-5,
            )
            del wrapper
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        config.GAME, config.SIZE = original_game, original_size
    assert parameter_counts == {19_020_290}, parameter_counts


def _drive_selfplay(native, name, rows, cols, win_length):
    action_size = cols if name == "connect4" else rows * cols
    engine = native.ParallelSelfPlay(
        4, 4, 8, name, rows, cols, win_length,
        config.CPUCT_INIT, config.DIRICHLET_TOTAL_CONCENTRATION,
        config.DIRICHLET_EPSILON, max(1, rows * cols // 2), 1234,
    )
    loops = 0
    while not engine.is_finished():
        boards = engine.get_states_to_evaluate()
        if len(boards):
            policies = np.full((len(boards), action_size), 1.0 / action_size, np.float32)
            values = np.zeros(len(boards), dtype=np.float32)
            engine.set_evaluations(policies, values)
        loops += 1
        assert loops < 20_000, f"native {name} self-play stalled"
    boards, policies, values = engine.get_train_examples()
    assert boards.ndim == 3 and boards.shape[1:] == (rows, cols)
    assert policies.shape == (len(boards), action_size)
    assert values.shape == (len(boards),)
    assert np.allclose(np.asarray(policies).sum(axis=1), 1.0, atol=1e-5)


def _drive_arena(native, name, rows, cols, win_length):
    action_size = cols if name == "connect4" else rows * cols
    arena = native.ParallelArena(
        4, 8, name, rows, cols, win_length,
        config.CPUCT_INIT, 5678, 2,
    )
    loops = 0
    while not arena.is_finished():
        for model in (1, 2):
            boards = arena.get_states_to_evaluate(model)
            if len(boards):
                policies = np.full(
                    (len(boards), action_size), 1.0 / action_size, np.float32
                )
                values = np.zeros(len(boards), dtype=np.float32)
                arena.set_evaluations(model, policies, values)
        loops += 1
        assert loops < 20_000, f"native {name} arena stalled"
    assert sum(map(int, arena.get_results())) == 4
    assert len(arena.get_game_results()) == 4


def main():
    base_dir = Path(__file__).resolve().parent
    _assert_reference_budget()
    native = _native_module(base_dir)
    _assert_rule_examples()
    _assert_python_native_parity(native)
    _assert_network_shapes()
    _drive_selfplay(native, "connect4", 6, 7, 4)
    _drive_selfplay(native, "hex", 4, 4, 0)
    _drive_arena(native, "connect4", 6, 7, 4)
    _drive_arena(native, "hex", 4, 4, 0)
    print("Cross-game fixed-v4 validation passed: Connect Four 7x6, Hex 4/6/8")


if __name__ == "__main__":
    main()
