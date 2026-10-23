"""Pre-registered protocol for the Mancala external-validity experiment.

This module deliberately overlays the shared configuration at process start
instead of changing ``config.py`` while the fixed-v4 Othello runs are active.
Mancala is analysed separately and is never added to the Othello state-space
regression.
"""

from __future__ import annotations

import os

import config


PROTOCOL_VERSION = "mancala-v1"
IMPLEMENTATION_VERSION = "native-mcts-v2"
EXPERIMENT_TAG = "external_validity"

PIT_COUNTS = (4, 6)
DEFAULT_PITS_PER_PLAYER = 6
INITIAL_STONES_PER_PIT = 4
MODEL_WIDTH = 1536
RESIDUAL_BLOCKS = 4
VALUE_HEAD_HIDDEN = 256
MAX_GENERATION = 200

KNOWN_OPTIMAL_OUTCOME = "first_player_win"
KNOWN_OPTIMAL_SCORE_MARGINS = {4: 2, 6: 10}
PUBLISHED_PERFECT_GAMES = {
    4: "02-2-3-0-2-21-303231-0-32-1-0",
    6: "25-10-3-3-5153-1-4-5-045-4-535452-53-4-1-3-2-0-54-1-3",
}
STATE_SPACE_COMPLEXITIES = {4: 700_687_130, 6: 13_100_000_000_000}
GAME_TREE_COMPLEXITIES = {4: 6.75e10, 6: 6.00e18}
AVERAGE_GAME_LENGTHS = {4: 23.05, 6: 30.75}
AVERAGE_BRANCHING_FACTORS = {4: 2.95, 6: 4.08}
RULE_REFERENCE = "Irving_Donkers_Uiterwijk_2000"
RULE_REFERENCE_URL = "https://graphics.stanford.edu/~irving/papers/irving2000_kalah.pdf"

BASELINE_GENERATION = 0
BASELINE_EVAL_GAMES = 1_000
BASELINE_EVAL_SEED_OFFSET = 9_750_000

OTHELLO_REFERENCE_PARAMETERS = 19_020_803

_APPLIED = False
_ORIGINAL_PROTOCOL_DICT = config.protocol_dict
_ORIGINAL_KNOWN_OPTIMAL_OUTCOME = config.known_optimal_outcome


def total_stones(pits_per_player=None):
    pits = config.SIZE if pits_per_player is None else int(pits_per_player)
    return 2 * pits * INITIAL_STONES_PER_PIT


def mancala_parameter_count(pits_per_player=None):
    """Trainable parameters of the residual MLP for the selected Kalah size."""
    pits = config.SIZE if pits_per_player is None else int(pits_per_player)
    if pits not in PIT_COUNTS:
        raise ValueError(f"Mancala pit count must be one of {PIT_COUNTS}")
    input_width = 2 * pits + 2
    width = MODEL_WIDTH
    input_layer = input_width * width + width
    block = 2 * (width * width + width) + 2 * (2 * width)
    policy = width * pits + pits
    value = width * VALUE_HEAD_HIDDEN + VALUE_HEAD_HIDDEN
    value += VALUE_HEAD_HIDDEN + 1
    return input_layer + RESIDUAL_BLOCKS * block + policy + value


def _protocol_dict(game=None, size=None, seed=None):
    game = config.GAME if game is None else game
    size = config.SIZE if size is None else size
    if game != "mancala" or size not in PIT_COUNTS:
        raise ValueError(
            "mancala-v1 is pre-registered only for literature-defined "
            f"Kalah(4,4) and Kalah(6,4); selected size={size}"
        )
    stones = total_stones(size)
    parameters = mancala_parameter_count(size)
    protocol = _ORIGINAL_PROTOCOL_DICT(game=game, size=size, seed=seed)
    protocol.pop("othello_training_augmentation", None)
    protocol.update({
        "study_role": "external_validity_not_pooled_with_othello_regression",
        "cross_game_quantitative_pooling": False,
        "within_mancala_comparison": "Kalah_4_4_vs_Kalah_6_4",
        "ruleset": f"Kalah_{size}_pits_4_stones",
        "ruleset_reference": RULE_REFERENCE,
        "ruleset_reference_url": RULE_REFERENCE_URL,
        "capture_rule": "capture_last_stone_even_when_opposite_pit_is_empty",
        "initial_stones_per_pit": INITIAL_STONES_PER_PIT,
        "total_stones": stones,
        "known_optimal_outcome": KNOWN_OPTIMAL_OUTCOME,
        "known_optimal_score_margin": KNOWN_OPTIMAL_SCORE_MARGINS[size],
        "published_perfect_game": PUBLISHED_PERFECT_GAMES[size],
        "literature_state_space_complexity": STATE_SPACE_COMPLEXITIES[size],
        "literature_game_tree_complexity": GAME_TREE_COMPLEXITIES[size],
        "literature_average_game_length": AVERAGE_GAME_LENGTHS[size],
        "literature_average_branching_factor": AVERAGE_BRANCHING_FACTORS[size],
        "require_known_outcome_gate": True,
        "pre_registered_max_generation": MAX_GENERATION,
        "evaluation_timing": "post_training_only_to_avoid_optional_stopping",
        "model_family": "residual_mlp_layernorm",
        "model_width": MODEL_WIDTH,
        "input_normalization": f"stone_count_divided_by_{stones}",
        "trainable_parameters": parameters,
        "othello_reference_parameters": OTHELLO_REFERENCE_PARAMETERS,
        "parameter_count_relative_difference": (
            parameters / OTHELLO_REFERENCE_PARAMETERS - 1.0
        ),
        "optimizer": "SGD",
        "training_augmentation": "none",
        "self_play_backend": "parallel_native_kalah_mcts_batched_nn",
        "evaluation_backend": "parallel_native_kalah_arena_batched_nn",
        "temperature_rule": "50pct_of_initial_non_store_stones",
        "mancala_baseline_generation": BASELINE_GENERATION,
        "mancala_baseline_eval_games": BASELINE_EVAL_GAMES,
        "mancala_baseline_role": "diagnostic_not_saturation_gate",
        "mancala_strength_claim": (
            "rolling_plateau_plus_known_outcome;"
            "generation_0_comparison_is_diagnostic;"
            "not_a_proof_of_optimal_policy"
        ),
    })
    return protocol


def apply():
    """Apply the isolated Mancala protocol to the current Python process."""
    global _APPLIED
    if _APPLIED:
        return config

    requested_game = os.environ.get("AZ_GAME", "mancala").lower()
    requested_size = int(os.environ.get("AZ_SIZE", str(DEFAULT_PITS_PER_PLAYER)))
    if requested_game != "mancala":
        raise ValueError("The Mancala entry point requires AZ_GAME=mancala")
    if requested_size not in PIT_COUNTS:
        raise ValueError(
            f"mancala-v1 requires AZ_SIZE in {PIT_COUNTS}; got {requested_size}"
        )
    if config.NUM_ITERS > MAX_GENERATION:
        raise ValueError(
            f"mancala-v1 has a pre-registered maximum of {MAX_GENERATION} generations"
        )
    if config.NUM_ITERS % 5:
        raise ValueError("mancala-v1 stopping generations must be multiples of 5")
    if config.ONLINE_EVALUATION:
        raise ValueError(
            "mancala-v1 requires AZ_ONLINE_EVAL=off; evaluate all seeds after training"
        )

    config.GAME = "mancala"
    config.SIZE = requested_size
    config.PROTOCOL_VERSION = PROTOCOL_VERSION
    config.IMPLEMENTATION_VERSION = IMPLEMENTATION_VERSION
    config.EXPERIMENT_TAG = EXPERIMENT_TAG

    # Same search, data, update and optimizer budgets as fixed-v4 Othello.
    config.SELF_PLAY_POSITIONS = 25_000
    config.SELF_PLAY_PARALLEL_GAMES = 128
    config.NUM_MCTS_SIMS = 200
    config.MODEL_CHANNELS = MODEL_WIDTH
    config.RESIDUAL_BLOCKS = RESIDUAL_BLOCKS
    config.VALUE_HEAD_HIDDEN = VALUE_HEAD_HIDDEN
    config.TRAIN_STEPS = 1_000
    config.BATCH_SIZE = 512
    config.LEARNING_RATE = 0.01
    config.MOMENTUM = 0.9
    config.WEIGHT_DECAY = 1e-4
    config.LR_MILESTONE_UPDATES = [56_000, 172_000, 284_000]
    config.LR_GAMMA = 0.1
    config.MAXLEN_QUEUE = 1_000_000
    config.BASE_CHECKPOINT_INTERVAL = 5
    config.CPUCT_BASE = 1.25
    config.CPUCT_INIT = 19_652.0
    config.DIRICHLET_EPSILON = 0.25
    config.DIRICHLET_TOTAL_CONCENTRATION = 10.0
    config.TEMPERATURE_FRACTION = 0.50
    config.EVAL_INTERVAL = 5
    config.COMPARE_GAP = 10
    config.NUM_EVAL_GAMES = 1_000
    config.EVAL_OPENING_RANDOM_MOVES = 4
    config.SATURATION_CONSECUTIVE = 5
    config.FIXED_ANCHOR_CONSECUTIVE = 5
    config.SATURATION_LOWER = 0.45
    config.SATURATION_UPPER = 0.55
    config.CONFIDENCE_Z = 1.96
    config.REQUIRE_KNOWN_OUTCOME_GATE = True
    config.ALLOW_CONFIG_MISMATCH = False
    config.ONLINE_EVALUATION = False

    config.MANCALA_BASELINE_GENERATION = BASELINE_GENERATION
    config.MANCALA_BASELINE_EVAL_GAMES = BASELINE_EVAL_GAMES
    config.MANCALA_BASELINE_EVAL_SEED_OFFSET = BASELINE_EVAL_SEED_OFFSET

    def _known_optimal_outcome(game=None, size=None):
        selected_game = config.GAME if game is None else game
        selected_size = config.SIZE if size is None else size
        if selected_game == "mancala" and selected_size in PIT_COUNTS:
            return KNOWN_OPTIMAL_OUTCOME
        return _ORIGINAL_KNOWN_OPTIMAL_OUTCOME(selected_game, selected_size)

    config.known_optimal_outcome = _known_optimal_outcome
    config.protocol_dict = _protocol_dict
    _APPLIED = True
    return config
