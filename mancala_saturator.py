"""Othello-aligned Mancala saturation with a generation-zero diagnostic."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from experiment_utils import atomic_json_dump
from mancala_native import evaluate_pair
from saturator import SaturationDetector


log = logging.getLogger(__name__)


class MancalaSaturationDetector(SaturationDetector):
    """Use the shared saturation rule and report generation-zero strength.

    Formal saturation is inherited unchanged from ``SaturationDetector``:
    rolling equivalence plus the known-outcome gate.  The fixed generation-zero
    comparison is retained as a continuous strength diagnostic, but cannot
    make a run pass or fail saturation.
    """

    def __init__(self, *args, **kwargs):
        self.baseline_generation = int(config.MANCALA_BASELINE_GENERATION)
        self.baseline_eval_games = int(config.MANCALA_BASELINE_EVAL_GAMES)
        super().__init__(*args, **kwargs)

    def evaluate(self, coach, current_iteration):
        record = super().evaluate(coach, current_iteration)
        if record is None:
            return None
        if "baseline_score_rate" in record:
            return record

        baseline_file = coach.getCheckpointFile(self.baseline_generation)
        baseline_path = Path(coach.args.checkpoint) / baseline_file
        if not baseline_path.is_file():
            raise FileNotFoundError(
                f"Required fixed Mancala strength baseline is missing: {baseline_path}"
            )

        log.info(
            "Mancala strength diagnostic: Gen %s vs Gen %s (%s paired games)",
            current_iteration,
            self.baseline_generation,
            self.baseline_eval_games,
        )
        baseline_net = coach.nnet.__class__(self.game)
        baseline_net.load_checkpoint(
            folder=coach.args.checkpoint,
            filename=baseline_file,
            load_training_state=False,
            restore_rng=False,
        )
        result = evaluate_pair(
            self.game,
            coach.nnet,
            baseline_net,
            num_games=self.baseline_eval_games,
            num_sims=coach.args.numMCTSSims,
            seed=config.SEED + config.MANCALA_BASELINE_EVAL_SEED_OFFSET,
        )
        low, high = self._score_confidence_interval(result.pair_scores)
        record.update({
            "baseline_generation": self.baseline_generation,
            "baseline_evaluation": result.as_dict(),
            "baseline_score_rate": result.score_rate,
            "baseline_confidence_low": low,
            "baseline_confidence_high": high,
            "baseline_role": "diagnostic_not_saturation_gate",
        })
        self._recompute_saturation()
        self._save_results()
        if self.plot_path:
            self.plot_results(config.experiment_name(), self.plot_path)
        log.info(
            "Baseline diagnostic score %.3f, 95%% CI [%.3f, %.3f]",
            result.score_rate,
            low,
            high,
        )
        return record

    def _save_results(self):
        if not self.results_path:
            return
        atomic_json_dump(self.results_path, {
            "protocol": config.protocol_dict(),
            "saturation_requirements": {
                "rolling_confidence_interval_inside": [
                    self.lower_bound,
                    self.upper_bound,
                ],
                "consecutive_evaluations": self.consecutive_count,
                "known_outcome_gate_required": config.REQUIRE_KNOWN_OUTCOME_GATE,
                "known_optimal_outcome": config.known_optimal_outcome(),
                "baseline_diagnostic": {
                    "baseline_generation": self.baseline_generation,
                    "paired_games": self.baseline_eval_games,
                    "role": "reported_as_score_and_95pct_CI_not_used_for_saturation",
                },
            },
            "records": self.records,
            "saturated": self.saturated,
            "saturation_generation": self.saturation_onset_generation,
            "saturation_onset_generation": self.saturation_onset_generation,
            "saturation_confirmation_generation": (
                self.saturation_confirmation_generation
            ),
        })

    def plot_results(self, game_name, save_path):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
        generations = self.generations

        ax = axes[0]
        if generations:
            rates = self.win_rates
            lows = [record["confidence_low"] for record in self.records]
            highs = [record["confidence_high"] for record in self.records]
            ax.plot(generations, rates, marker="o", label="Current vs 10-gen prior")
            ax.fill_between(generations, lows, highs, alpha=0.18, label="95% CI")
        ax.axhspan(self.lower_bound, self.upper_bound, alpha=0.12, color="green")
        ax.axhline(0.5, color="red", linestyle="--", linewidth=1)
        ax.set_ylabel("Rolling score rate")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="best")

        ax = axes[1]
        baseline_records = [
            record for record in self.records
            if "baseline_score_rate" in record
        ]
        if baseline_records:
            baseline_generations = [
                record["generation"] for record in baseline_records
            ]
            rates = [record["baseline_score_rate"] for record in baseline_records]
            lows = [record["baseline_confidence_low"] for record in baseline_records]
            highs = [record["baseline_confidence_high"] for record in baseline_records]
            ax.plot(
                baseline_generations,
                rates,
                marker="s",
                color="#7c3aed",
                label=f"Current vs Gen {self.baseline_generation}",
            )
            ax.fill_between(
                baseline_generations,
                lows,
                highs,
                alpha=0.18,
                color="#7c3aed",
                label="95% CI",
            )
        ax.axhline(
            0.5,
            color="#b45309",
            linestyle="--",
            label="Equal to generation 0 (50%)",
        )
        ax.set_xlabel("Generation")
        ax.set_ylabel("Score vs generation 0")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="best")

        if self.saturated:
            fig.suptitle(
                f"{game_name}: saturation onset {self.saturation_onset_generation}, "
                f"confirmed {self.saturation_confirmation_generation}"
            )
        else:
            fig.suptitle(f"{game_name}: saturation not yet confirmed")
        fig.tight_layout(rect=(0.02, 0.02, 0.99, 0.95))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
