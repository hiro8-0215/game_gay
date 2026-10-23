"""Fixed-v4 cross-game protocol for Connect Four and Hex.

This module deliberately lives beside :mod:`config` instead of extending it.
Existing Othello checkpoints hash ``config.py`` and the other original source
files; keeping those files byte-for-byte unchanged preserves resumability of
the experiments that are already running.

The learning/search constants below are imported from the Othello fixed-v4
protocol.  Only the game representation, action mapping and valid geometric
symmetries differ.
"""

from __future__ import annotations

import os


# A VS Code process can inherit stale AZ_* variables from an earlier Othello or
# Mancala shell.  They must not select or invalidate the reference module while
# this independent CG_* protocol imports its fixed numeric constants.
_saved_reference_environment = {
    name: os.environ.pop(name)
    for name in tuple(os.environ)
    if name.startswith("AZ_")
}
try:
    import config as _reference
finally:
    os.environ.update(_saved_reference_environment)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be on/off, true/false, yes/no, or 1/0")


PROTOCOL_VERSION = _reference.PROTOCOL_VERSION
IMPLEMENTATION_VERSION = "placement-v1"
EXPERIMENT_TAG = _reference.EXPERIMENT_TAG

SEEDS = list(_reference.SEEDS)
SEED = int(os.environ.get("CG_SEED", SEEDS[0]))
GAME = os.environ.get("CG_GAME", "hex").lower()
SIZE = int(os.environ.get("CG_SIZE", "4"))
NUM_ITERS = int(os.environ.get("CG_NUM_ITERS", "100"))
ONLINE_EVALUATION = _env_bool("CG_ONLINE_EVAL", False)
DENSE_4X4_CHECKPOINTS = _env_bool("CG_4X4_EVERY_GEN_CHECKPOINTS", True)

# Imported rather than copied: these are numerically identical to Othello
# fixed-v4 by construction.
SELF_PLAY_POSITIONS = _reference.SELF_PLAY_POSITIONS
SELF_PLAY_PARALLEL_GAMES = _reference.SELF_PLAY_PARALLEL_GAMES
NUM_MCTS_SIMS = _reference.NUM_MCTS_SIMS
MODEL_CHANNELS = _reference.MODEL_CHANNELS
RESIDUAL_BLOCKS = _reference.RESIDUAL_BLOCKS
VALUE_HEAD_HIDDEN = _reference.VALUE_HEAD_HIDDEN
TRAIN_STEPS = _reference.TRAIN_STEPS
BATCH_SIZE = _reference.BATCH_SIZE
LEARNING_RATE = _reference.LEARNING_RATE
MOMENTUM = _reference.MOMENTUM
WEIGHT_DECAY = _reference.WEIGHT_DECAY
LR_MILESTONE_UPDATES = list(_reference.LR_MILESTONE_UPDATES)
LR_GAMMA = _reference.LR_GAMMA
MAXLEN_QUEUE = _reference.MAXLEN_QUEUE
BASE_CHECKPOINT_INTERVAL = _reference.BASE_CHECKPOINT_INTERVAL
CPUCT_BASE = _reference.CPUCT_BASE
CPUCT_INIT = _reference.CPUCT_INIT
DIRICHLET_EPSILON = _reference.DIRICHLET_EPSILON
DIRICHLET_TOTAL_CONCENTRATION = _reference.DIRICHLET_TOTAL_CONCENTRATION
TEMPERATURE_FRACTION = _reference.TEMPERATURE_FRACTION
EVAL_INTERVAL = _reference.EVAL_INTERVAL
COMPARE_GAP = _reference.COMPARE_GAP
NUM_EVAL_GAMES = _reference.NUM_EVAL_GAMES
EVAL_OPENING_RANDOM_MOVES = _reference.EVAL_OPENING_RANDOM_MOVES
SATURATION_CONSECUTIVE = _reference.SATURATION_CONSECUTIVE
FIXED_ANCHOR_CONSECUTIVE = _reference.FIXED_ANCHOR_CONSECUTIVE
SATURATION_LOWER = _reference.SATURATION_LOWER
SATURATION_UPPER = _reference.SATURATION_UPPER
CONFIDENCE_Z = _reference.CONFIDENCE_Z
ALLOW_CONFIG_MISMATCH = False
REQUIRE_KNOWN_OUTCOME_GATE = True

CONNECT4_HEIGHT = 6
CONNECT4_WIDTH = 7
CONNECT4_WIN_LENGTH = 4


if GAME not in {"connect4", "hex"}:
    raise ValueError("CG_GAME must be 'connect4' or 'hex'")
if GAME == "connect4" and SIZE != CONNECT4_WIDTH:
    raise ValueError("Connect Four is pre-registered only as the standard 7x6 game (CG_SIZE=7)")
if GAME == "hex" and SIZE not in {4, 6, 8}:
    raise ValueError("Hex is pre-registered at board sizes 4, 6 and 8")
if SEED not in SEEDS:
    raise ValueError(f"CG_SEED must be one of the pre-registered seeds: {SEEDS}")
if NUM_ITERS <= 0 or NUM_ITERS % EVAL_INTERVAL:
    raise ValueError(
        f"CG_NUM_ITERS must be a positive multiple of {EVAL_INTERVAL}"
    )


def board_shape(game: str | None = None, size: int | None = None) -> tuple[int, int]:
    game = GAME if game is None else game
    size = SIZE if size is None else size
    if game == "connect4":
        return CONNECT4_HEIGHT, CONNECT4_WIDTH
    return size, size


def action_size(game: str | None = None, size: int | None = None) -> int:
    game = GAME if game is None else game
    rows, cols = board_shape(game, size)
    return cols if game == "connect4" else rows * cols


def max_playable_moves(game: str | None = None, size: int | None = None) -> int:
    rows, cols = board_shape(game, size)
    return rows * cols


def temperature_threshold(game: str | None = None, size: int | None = None) -> int:
    return max(1, int(round(max_playable_moves(game, size) * TEMPERATURE_FRACTION)))


def checkpoint_interval(game: str | None = None, size: int | None = None) -> int:
    game = GAME if game is None else game
    size = SIZE if size is None else size
    if game == "hex" and size == 4 and DENSE_4X4_CHECKPOINTS:
        return 1
    return BASE_CHECKPOINT_INTERVAL


def known_optimal_outcome(game: str | None = None, size: int | None = None) -> str:
    # Standard Connect Four is a first-player win.  Hex without the pie rule
    # cannot draw and has a first-player winning strategy on every finite board.
    del game, size
    return "first_player_win"


def experiment_name(
    game: str | None = None,
    size: int | None = None,
    seed: int | None = None,
) -> str:
    game = GAME if game is None else game
    size = SIZE if size is None else size
    seed = SEED if seed is None else seed
    variant = "7x6" if game == "connect4" else str(size)
    return (
        f"{game}_{variant}_{EXPERIMENT_TAG}_{PROTOCOL_VERSION}_"
        f"{IMPLEMENTATION_VERSION}_seed{seed}"
    )


def protocol_dict(
    game: str | None = None,
    size: int | None = None,
    seed: int | None = None,
) -> dict:
    game = GAME if game is None else game
    size = SIZE if size is None else size
    seed = SEED if seed is None else seed
    rows, cols = board_shape(game, size)
    augmentation = (
        "one_uniform_random_horizontal_reflection_per_sample"
        if game == "connect4"
        else "one_uniform_random_identity_or_180_rotation_per_sample"
    )
    policy_mapping = (
        "one_logit_per_column_from_mean_pooled_spatial_policy_map"
        if game == "connect4"
        else "one_logit_per_board_cell"
    )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "experiment_tag": EXPERIMENT_TAG,
        "game": game,
        "size": size,
        "board_shape": [rows, cols],
        "action_size": action_size(game, size),
        "seed": seed,
        "self_play_positions": SELF_PLAY_POSITIONS,
        "self_play_parallel_games": SELF_PLAY_PARALLEL_GAMES,
        "num_mcts_sims": NUM_MCTS_SIMS,
        "model_channels": MODEL_CHANNELS,
        "residual_blocks": RESIDUAL_BLOCKS,
        "value_head_hidden": VALUE_HEAD_HIDDEN,
        "train_steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "lr_milestone_updates": list(LR_MILESTONE_UPDATES),
        "lr_gamma": LR_GAMMA,
        "replay_buffer_positions": MAXLEN_QUEUE,
        "checkpoint_interval": checkpoint_interval(game, size),
        "checkpoint_policy": "hex_4x4_every_generation_if_enabled; otherwise_every_5",
        "numbered_checkpoint_contents": "model_only",
        "restart_checkpoint": "best.pth.tar_full_state_every_generation",
        "cpuct_base": CPUCT_BASE,
        "cpuct_init": CPUCT_INIT,
        "dirichlet_epsilon": DIRICHLET_EPSILON,
        "dirichlet_total_concentration": DIRICHLET_TOTAL_CONCENTRATION,
        "temperature_fraction": TEMPERATURE_FRACTION,
        "temperature_threshold": temperature_threshold(game, size),
        "training_augmentation": augmentation,
        "policy_mapping": policy_mapping,
        "hex_pie_rule": False if game == "hex" else None,
        "deterministic_algorithms": True,
        "eval_interval": EVAL_INTERVAL,
        "compare_gap": COMPARE_GAP,
        "num_eval_games": NUM_EVAL_GAMES,
        "eval_opening_random_moves": EVAL_OPENING_RANDOM_MOVES,
        "saturation_consecutive": SATURATION_CONSECUTIVE,
        "fixed_anchor_consecutive": FIXED_ANCHOR_CONSECUTIVE,
        "saturation_bounds": [SATURATION_LOWER, SATURATION_UPPER],
        "confidence_z": CONFIDENCE_Z,
        "confidence_unit": "paired_opening_cluster",
        "known_optimal_outcome": known_optimal_outcome(game, size),
        "require_known_outcome_gate": True,
        "known_outcome_diagnostic": "same_model_standard_start_mcts",
        "comparison_reference": "Othello fixed-v4 numeric learning/search budget",
    }
