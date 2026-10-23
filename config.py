"""Fixed protocol for the state-space scaling study.

Only the game representation (board/action dimensions) and the state-space size
are allowed to vary in the primary Othello experiment.  Training capacity,
search budget and measurement rules are fixed across board sizes.
"""

from __future__ import annotations

import os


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

PROTOCOL_VERSION = "fixed-v4"
IMPLEMENTATION_VERSION = "perf-v1"
EXPERIMENT_TAG = "state_space_fixed"

# One independent run uses one seed.  Repeat the experiment with the listed
# seeds and aggregate the saturation cost after all runs are complete.
SEEDS = [42, 43, 44]
SEED = int(os.environ.get("AZ_SEED", SEEDS[0]))

# "othello" is the primary within-family scaling experiment.  Mancala is an
# external-validity experiment and is not pooled into the Othello regression.
GAME = os.environ.get("AZ_GAME", "othello").lower()
SIZE = int(os.environ.get("AZ_SIZE", "8"))

# ---------------------------------------------------------------------------
# Fixed learning/search budget (identical for Othello 4x4, 6x6 and 8x8)
# ---------------------------------------------------------------------------
# This is a requested stopping generation, not a learning hyperparameter.
# Re-running the same game/size/seed with a larger value resumes the identical
# protocol from best.pth.tar without rescaling any schedule.
NUM_ITERS = int(os.environ.get("AZ_NUM_ITERS", "100"))
# Online evaluation only measures progress and never updates the network.
# It can be toggled between staged executions without changing training.
ONLINE_EVALUATION = _env_bool("AZ_ONLINE_EVAL", False)

# Optional dense observation for the fast 4x4 learning phase.  It affects only
# model snapshot persistence; 6x6 and 8x8 always retain the common 5-gen grid.
FOUR_BY_FOUR_EVERY_GEN_CHECKPOINTS = _env_bool(
    "AZ_4X4_EVERY_GEN_CHECKPOINTS", True
)
SELF_PLAY_POSITIONS = 25_000       # raw, pre-symmetry positions per iteration
SELF_PLAY_PARALLEL_GAMES = 512
NUM_MCTS_SIMS = 200

MODEL_CHANNELS = 512
RESIDUAL_BLOCKS = 4
VALUE_HEAD_HIDDEN = 256

TRAIN_STEPS = 1_000
BATCH_SIZE = 512
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# Milestones are absolute cumulative optimizer updates.  They never depend on
# the requested stopping generation, so staged 100 -> 200 execution is
# learning-equivalent to one uninterrupted run to generation 200.
LR_MILESTONE_UPDATES = [56_000, 172_000, 284_000]
LR_GAMMA = 0.1

# Global sliding window measured in raw positions.  Archives on disk are kept
# separately and never expand the active replay buffer.  One million positions
# retain 40 complete fixed-size generations and avoid the eight-generation
# memory bottleneck observed in the fixed-v3 8x8 pilot.
MAXLEN_QUEUE = 1_000_000

# Historical model snapshots are required only on the common five-generation
# observation grid.
# A full restart checkpoint (best.pth.tar) is atomically replaced every
# generation; numbered snapshots omit optimizer state to keep 512-channel runs
# practical without changing any learning calculation.
BASE_CHECKPOINT_INTERVAL = 5

# ---------------------------------------------------------------------------
# Exploration: same rule across sizes, not hand-tuned per-size constants
# ---------------------------------------------------------------------------
CPUCT_BASE = 1.25
CPUCT_INIT = 19_652.0
DIRICHLET_EPSILON = 0.25

# A symmetric Dirichlet uses alpha = TOTAL_CONCENTRATION / legal_action_count.
# This keeps the total concentration comparable when branching factor changes.
DIRICHLET_TOTAL_CONCENTRATION = 10.0

# Temperature 1 is used for the first half of the playable board squares.
TEMPERATURE_FRACTION = 0.50

# ---------------------------------------------------------------------------
# Saturation measurement (identical for every primary experiment)
# ---------------------------------------------------------------------------
# Observe every five generations while retaining a ten-generation comparison
# gap.  Thus Gen 15 is compared with Gen 5, Gen 20 with Gen 10, and so on.
EVAL_INTERVAL = 5
COMPARE_GAP = 10
NUM_EVAL_GAMES = 1_000
EVAL_OPENING_RANDOM_MOVES = 4
SATURATION_CONSECUTIVE = 5
FIXED_ANCHOR_CONSECUTIVE = 5
SATURATION_LOWER = 0.45
SATURATION_UPPER = 0.55
CONFIDENCE_Z = 1.96

# A theoretical-outcome diagnostic is evaluated from the untouched standard
# initial position with the same model playing both colours.  Matching this is
# necessary for declaring saturation, but is not by itself a proof of perfect
# play (a weak policy can occasionally reach the same outcome).
REQUIRE_KNOWN_OUTCOME_GATE = GAME == "othello"


def known_optimal_outcome(game: str | None = None, size: int | None = None) -> str | None:
    game = GAME if game is None else game
    size = SIZE if size is None else size
    if game != "othello":
        return None
    return {4: "second_player_win", 6: "second_player_win", 8: "draw"}.get(size)

# A mismatch between the saved protocol and the current protocol must be an
# explicit decision; silently resuming a different experiment is forbidden.
ALLOW_CONFIG_MISMATCH = False


if GAME not in {"othello", "mancala"}:
    raise ValueError("AZ_GAME must be 'othello' or 'mancala'")
if SIZE <= 0 or (GAME == "othello" and (SIZE < 4 or SIZE % 2)):
    raise ValueError("AZ_SIZE must be a positive Mancala size or an even Othello size >= 4")
if SEED not in SEEDS:
    raise ValueError(f"AZ_SEED must be one of the pre-registered seeds: {SEEDS}")
if NUM_ITERS <= 0:
    raise ValueError("AZ_NUM_ITERS must be positive")
if NUM_ITERS % EVAL_INTERVAL:
    raise ValueError(
        f"AZ_NUM_ITERS must be a multiple of the {EVAL_INTERVAL}-generation evaluation interval"
    )


def max_playable_moves(game: str | None = None, size: int | None = None) -> int:
    """Return the common temperature-horizon denominator for a game variant."""
    game = GAME if game is None else game
    size = SIZE if size is None else size
    if game == "othello":
        return size * size - 4
    # Mancala does not have a strict short horizon.  2*n*4 is a stable,
    # pre-registered normalization based on the initial number of stones.
    return 2 * size * 4


def temperature_threshold(game: str | None = None, size: int | None = None) -> int:
    return max(1, int(round(max_playable_moves(game, size) * TEMPERATURE_FRACTION)))


def checkpoint_interval(game: str | None = None, size: int | None = None) -> int:
    """Return the persistence interval without changing the learning process."""
    game = GAME if game is None else game
    size = SIZE if size is None else size
    if game == "othello" and size == 4 and FOUR_BY_FOUR_EVERY_GEN_CHECKPOINTS:
        return 1
    return BASE_CHECKPOINT_INTERVAL


def experiment_name(game: str | None = None, size: int | None = None, seed: int | None = None) -> str:
    game = GAME if game is None else game
    size = SIZE if size is None else size
    seed = SEED if seed is None else seed
    return (
        f"{game}_{size}_{EXPERIMENT_TAG}_{PROTOCOL_VERSION}_"
        f"{IMPLEMENTATION_VERSION}_seed{seed}"
    )


def protocol_dict(game: str | None = None, size: int | None = None, seed: int | None = None) -> dict:
    """Serializable protocol snapshot stored with every run/checkpoint."""
    game = GAME if game is None else game
    size = SIZE if size is None else size
    seed = SEED if seed is None else seed
    return {
        "protocol_version": PROTOCOL_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "experiment_tag": EXPERIMENT_TAG,
        "game": game,
        "size": size,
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
        "checkpoint_policy": "4x4_every_generation_if_enabled; otherwise_every_5",
        "numbered_checkpoint_contents": "model_only",
        "restart_checkpoint": "best.pth.tar_full_state_every_generation",
        "cpuct_base": CPUCT_BASE,
        "cpuct_init": CPUCT_INIT,
        "dirichlet_epsilon": DIRICHLET_EPSILON,
        "dirichlet_total_concentration": DIRICHLET_TOTAL_CONCENTRATION,
        "temperature_fraction": TEMPERATURE_FRACTION,
        "temperature_threshold": temperature_threshold(game, size),
        "othello_training_augmentation": "one_uniform_random_D4_per_sample",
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
        "require_known_outcome_gate": game == "othello",
        "known_outcome_diagnostic": "same_model_standard_start_mcts",
    }
