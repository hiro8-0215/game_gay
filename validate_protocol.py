"""Fast pre-flight validation for the fixed research protocol."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

import config
import fast_mcts
from othello.OthelloGame import OthelloGame
from othello.pytorch.OthelloNNet import OthelloNNet
from othello.pytorch.NNet import NNetWrapper, args as othello_train_args
from replay_buffer import ReplayBuffer
from utils import dotdict


def _uniform_evaluation(boards, action_size):
    count = int(boards.shape[0])
    policies = np.full((count, action_size), 1.0 / action_size, dtype=np.float32)
    values = np.zeros(count, dtype=np.float32)
    return policies, values


def _reference_d4(boards, policies, rotations, flips):
    """The former per-position transform, kept here as an equivalence oracle."""
    out_boards = []
    out_policies = []
    size = boards.shape[1]
    for board, policy, rotation, flip in zip(boards, policies, rotations, flips):
        transformed_board = np.rot90(board, int(rotation))
        transformed_policy = np.rot90(policy[:-1].reshape(size, size), int(rotation))
        if flip:
            transformed_board = np.fliplr(transformed_board)
            transformed_policy = np.fliplr(transformed_policy)
        out_boards.append(np.ascontiguousarray(transformed_board))
        out_policies.append(np.append(transformed_policy.ravel(), policy[-1]))
    return np.asarray(out_boards, dtype=np.float32), np.asarray(out_policies, dtype=np.float32)


def _validate_replay_and_device_sampling():
    size = 6
    action_size = size * size + 1
    capacity = 23
    replay = ReplayBuffer(capacity, (size, size), action_size)
    all_boards = np.arange(31 * size * size, dtype=np.float32).reshape(31, size, size)
    all_policies = np.arange(31 * action_size, dtype=np.float32).reshape(31, action_size)
    all_values = np.arange(31, dtype=np.float32)
    replay.extend(all_boards[:17], all_policies[:17], all_values[:17])
    replay.extend(all_boards[17:], all_policies[17:], all_values[17:])
    expected = (all_boards[-capacity:], all_policies[-capacity:], all_values[-capacity:])
    for actual, wanted in zip(replay.chronological_arrays(), expected):
        assert np.array_equal(actual, wanted)

    old_batch_size = othello_train_args.batch_size
    othello_train_args.batch_size = 13
    try:
        wrapper = NNetWrapper(OthelloGame(size))
        logical_boards, logical_policies, logical_values = replay.chronological_arrays()
        seed = 24680
        np.random.seed(seed)
        sample_ids = np.random.randint(capacity, size=othello_train_args.batch_size)
        rotations = np.random.randint(0, 4, size=othello_train_args.batch_size)
        flips = np.random.randint(0, 2, size=othello_train_args.batch_size).astype(bool)
        expected_boards, expected_policies = _reference_d4(
            logical_boards[sample_ids], logical_policies[sample_ids], rotations, flips
        )
        expected_values = logical_values[sample_ids]
        expected_next_rng = np.random.randint(0, 2**30, size=8)

        storage = tuple(
            torch.as_tensor(array, dtype=torch.float32, device=wrapper.device)
            for array in replay.storage_arrays()
        )
        np.random.seed(seed)
        actual = wrapper._sample_device_batch(
            storage, replay.physical_indices, len(replay)
        )
        actual_next_rng = np.random.randint(0, 2**30, size=8)
        actual_arrays = tuple(tensor.cpu().numpy() for tensor in actual)
        assert np.array_equal(actual_arrays[0], expected_boards)
        assert np.array_equal(actual_arrays[1], expected_policies)
        assert np.array_equal(actual_arrays[2], expected_values)
        assert np.array_equal(actual_next_rng, expected_next_rng)
    finally:
        othello_train_args.batch_size = old_batch_size


def _native_selfplay_snapshot(seed):
    size = 4
    action_size = size * size + 1
    engine = fast_mcts.ParallelSelfPlay(
        8,
        12,
        3,
        size,
        config.CPUCT_INIT,
        config.DIRICHLET_TOTAL_CONCENTRATION,
        config.DIRICHLET_EPSILON,
        config.temperature_threshold(size=size),
        seed,
    )
    while not engine.is_finished():
        boards = engine.get_states_to_evaluate()
        if boards.shape[0]:
            policies, values = _uniform_evaluation(boards, action_size)
            engine.set_evaluations(policies, values)
    arrays = tuple(np.asarray(array) for array in engine.get_train_examples())
    return arrays, engine.get_completed_games()


def main():
    root = Path(__file__).resolve().parent
    source_hash = hashlib.sha256((root / "othello_mcts.cpp").read_bytes()).hexdigest()
    assert fast_mcts.source_sha256 == source_hash, "fast_mcts must be rebuilt"
    assert fast_mcts.openmp_enabled, "fast_mcts must be compiled with OpenMP"
    assert int(fast_mcts.openmp_max_threads) >= 1
    assert config.NUM_ITERS > 0
    assert config.NUM_ITERS % config.EVAL_INTERVAL == 0
    assert config.NUM_MCTS_SIMS == 200
    assert config.MODEL_CHANNELS == 512
    assert config.RESIDUAL_BLOCKS == 4
    assert config.MAXLEN_QUEUE == 1_000_000
    assert config.TRAIN_STEPS == 1_000
    assert config.BASE_CHECKPOINT_INTERVAL == config.EVAL_INTERVAL == 5
    assert config.checkpoint_interval(game="othello", size=4) in {1, 5}
    assert config.checkpoint_interval(game="othello", size=6) == 5
    assert config.checkpoint_interval(game="othello", size=8) == 5
    assert config.COMPARE_GAP == 10
    assert config.COMPARE_GAP % config.EVAL_INTERVAL == 0
    assert config.LR_MILESTONE_UPDATES == [56_000, 172_000, 284_000]

    protocols = [config.protocol_dict(game="othello", size=size, seed=42) for size in (4, 6, 8)]
    assert "num_iters" not in protocols[0]
    differing = {
        key for key in protocols[0]
        if len({json_safe(protocol[key]) for protocol in protocols}) > 1
    }
    expected_differing = {"size", "temperature_threshold", "known_optimal_outcome"}
    if config.FOUR_BY_FOUR_EVERY_GEN_CHECKPOINTS:
        expected_differing.add("checkpoint_interval")
    assert differing == expected_differing, differing

    net_args = dotdict({
        "num_channels": config.MODEL_CHANNELS,
        "num_res_blocks": config.RESIDUAL_BLOCKS,
        "value_head_hidden": config.VALUE_HEAD_HIDDEN,
    })
    parameter_counts = []
    for size in (4, 6, 8):
        model = OthelloNNet(OthelloGame(size), net_args)
        parameter_counts.append(sum(parameter.numel() for parameter in model.parameters()))
        policy, value = model(torch.zeros(2, size, size))
        assert policy.shape == (2, size * size + 1)
        assert value.shape == (2, 1)
    assert len(set(parameter_counts)) == 1, parameter_counts

    _validate_replay_and_device_sampling()

    native_a = _native_selfplay_snapshot(98765)
    native_b = _native_selfplay_snapshot(98765)
    for array_a, array_b in zip(native_a[0], native_b[0]):
        assert np.array_equal(array_a, array_b)
    assert native_a[1:] == native_b[1:]

    arena = fast_mcts.ParallelArena(20, 2, 4, config.CPUCT_INIT, 12345, 4)
    while not arena.is_finished():
        for model_id in (1, 2):
            boards = arena.get_states_to_evaluate(model_id)
            if boards.shape[0]:
                policies, values = _uniform_evaluation(boards, 17)
                arena.set_evaluations(model_id, policies, values)
    results = tuple(map(int, arena.get_results()))
    game_results = np.asarray(arena.get_game_results(), dtype=np.int32)
    assert arena.get_completed_games() == 20 and sum(results) == 20
    assert np.array_equal(game_results[:10], game_results[10:])

    print("Fixed protocol validation passed")
    print("Othello trainable parameters:", parameter_counts[0])
    print("Native OpenMP max threads:", int(fast_mcts.openmp_max_threads))
    print("Native paired-arena results:", results)
    print("Replay, GPU D4 sampling, RNG-order, and native determinism: passed")


def json_safe(value):
    if isinstance(value, list):
        return tuple(value)
    return value


if __name__ == "__main__":
    main()
