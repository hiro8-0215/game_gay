"""Persistent, confidence-aware saturation measurement."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from evaluation import evaluate_pair
from experiment_utils import atomic_json_dump


log = logging.getLogger(__name__)


class SaturationDetector:
    def __init__(
        self,
        game,
        eval_interval=10,
        compare_gap=10,
        consecutive_count=5,
        num_eval_games=400,
        lower_bound=0.45,
        upper_bound=0.55,
        confidence_z=1.96,
        results_path=None,
        plot_path=None,
    ):
        self.game = game
        self.eval_interval = eval_interval
        self.compare_gap = compare_gap
        self.consecutive_count = consecutive_count
        self.num_eval_games = num_eval_games
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.confidence_z = confidence_z
        self.results_path = Path(results_path) if results_path else None
        self.plot_path = Path(plot_path) if plot_path else None
        self.records = []
        self.saturated = False
        self.saturation_onset_generation = None
        self.saturation_confirmation_generation = None
        # Backward-compatible alias: historically this meant the first
        # generation in the qualifying consecutive window.
        self.saturation_gen = None
        self._load_results()

    @property
    def generations(self):
        return [record["generation"] for record in self.records]

    @property
    def win_rates(self):
        return [record["score_rate"] for record in self.records]

    def evaluate(self, coach, current_iteration):
        if current_iteration < self.compare_gap or current_iteration % self.eval_interval != 0:
            return None
        for record in self.records:
            if record["generation"] == current_iteration:
                return record

        past_iteration = current_iteration - self.compare_gap
        past_file = coach.getCheckpointFile(past_iteration)
        if not os.path.exists(os.path.join(coach.args.checkpoint, past_file)):
            raise FileNotFoundError(f"Required comparison model is missing: {past_file}")

        log.info(
            "Saturation evaluation: Gen %s vs Gen %s (%s paired games)",
            current_iteration,
            past_iteration,
            self.num_eval_games,
        )
        past_net = coach.nnet.__class__(self.game)
        past_net.load_checkpoint(
            folder=coach.args.checkpoint,
            filename=past_file,
            load_training_state=False,
            restore_rng=False,
        )
        result = evaluate_pair(
            self.game,
            coach.nnet,
            past_net,
            num_games=self.num_eval_games,
            num_sims=coach.args.numMCTSSims,
            seed=config.SEED + 9_000_000,
        )
        standard_start = evaluate_pair(
            self.game,
            coach.nnet,
            coach.nnet,
            num_games=2,
            num_sims=coach.args.numMCTSSims,
            seed=config.SEED + 9_500_000,
            opening_random_moves=0,
        )
        standard_outcome = self._same_model_outcome(standard_start)
        expected_outcome = config.known_optimal_outcome()
        low, high = self._score_confidence_interval(result.pair_scores)
        record = {
            "generation": current_iteration,
            "past_generation": past_iteration,
            **result.as_dict(),
            "confidence_low": low,
            "confidence_high": high,
            "confidence_z": self.confidence_z,
            "standard_start_selfplay": standard_start.as_dict(),
            "standard_start_outcome": standard_outcome,
            "known_optimal_outcome": expected_outcome,
            "known_outcome_match": (
                expected_outcome is None or standard_outcome == expected_outcome
            ),
        }
        self.records.append(record)
        self.records.sort(key=lambda item: item["generation"])
        self._recompute_saturation()
        self._save_results()
        if self.plot_path:
            self.plot_results(config.experiment_name(), self.plot_path)
        log.info(
            "Score rate %.3f, 95%% CI [%.3f, %.3f]",
            result.score_rate,
            low,
            high,
        )
        return record

    @staticmethod
    def _same_model_outcome(result):
        if result.draws == result.total:
            return "draw"
        if (
            result.model1_wins_first + result.model2_wins_first == result.total
        ):
            return "first_player_win"
        if (
            result.model1_wins_second + result.model2_wins_second == result.total
        ):
            return "second_player_win"
        return "inconsistent"

    def _score_confidence_interval(self, pair_scores):
        # The two colour-swapped games share an opening and therefore are not
        # independent observations.  Treat each opening pair as one cluster.
        n = len(pair_scores)
        if n <= 1:
            return 0.0, 1.0
        mean = sum(pair_scores) / n
        sample_variance = sum((score - mean) ** 2 for score in pair_scores) / (n - 1)
        margin = self.confidence_z * math.sqrt(sample_variance / n)
        return max(0.0, mean - margin), min(1.0, mean + margin)

    def _recompute_saturation(self):
        self.saturated = False
        self.saturation_onset_generation = None
        self.saturation_confirmation_generation = None
        self.saturation_gen = None
        for end in range(self.consecutive_count - 1, len(self.records)):
            window = self.records[end - self.consecutive_count + 1:end + 1]
            consecutive_generations = all(
                window[idx]["generation"] - window[idx - 1]["generation"] == self.eval_interval
                for idx in range(1, len(window))
            )
            in_range = all(
                record["confidence_low"] >= self.lower_bound
                and record["confidence_high"] <= self.upper_bound
                for record in window
            )
            outcome_gate = (
                not config.REQUIRE_KNOWN_OUTCOME_GATE
                or all(record.get("known_outcome_match", False) for record in window)
            )
            if consecutive_generations and in_range and outcome_gate:
                self.saturated = True
                self.saturation_onset_generation = window[0]["generation"]
                self.saturation_confirmation_generation = window[-1]["generation"]
                self.saturation_gen = self.saturation_onset_generation
                break

    def _load_results(self):
        if not self.results_path or not self.results_path.exists():
            return
        with self.results_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("protocol") != config.protocol_dict() and not config.ALLOW_CONFIG_MISMATCH:
            raise ValueError("Saved saturation results use a different protocol")
        self.records = list(data.get("records", []))
        self._recompute_saturation()

    def _save_results(self):
        if not self.results_path:
            return
        atomic_json_dump(self.results_path, {
            "protocol": config.protocol_dict(),
            "saturation_requirements": {
                "rolling_confidence_interval_inside": [self.lower_bound, self.upper_bound],
                "consecutive_evaluations": self.consecutive_count,
                "known_outcome_gate_required": config.REQUIRE_KNOWN_OUTCOME_GATE,
                "known_optimal_outcome": config.known_optimal_outcome(),
            },
            "records": self.records,
            "saturated": self.saturated,
            # Kept for readers of fixed-v3 data written before the distinction
            # between onset and confirmation was made explicit.
            "saturation_generation": self.saturation_onset_generation,
            "saturation_onset_generation": self.saturation_onset_generation,
            "saturation_confirmation_generation": self.saturation_confirmation_generation,
        })

    def plot_results(self, game_name, save_path):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 6))
        generations = self.generations
        rates = self.win_rates
        if generations:
            lows = [record["confidence_low"] for record in self.records]
            highs = [record["confidence_high"] for record in self.records]
            plt.plot(generations, rates, marker="o", label=f"Score vs {self.compare_gap}-gen prior")
            plt.fill_between(generations, lows, highs, alpha=0.18, label="95% confidence interval")
            matched = [
                record["generation"] for record in self.records
                if record.get("known_outcome_match") is True
            ]
            failed = [
                record["generation"] for record in self.records
                if record.get("known_outcome_match") is False
            ]
            if matched:
                plt.scatter(
                    matched, [-0.025] * len(matched), marker="o", color="green",
                    s=28, label="Known standard-start outcome matched",
                )
            if failed:
                plt.scatter(
                    failed, [-0.025] * len(failed), marker="x", color="darkred",
                    s=34, label="Known standard-start outcome not matched",
                )
        plt.axhspan(
            self.lower_bound,
            self.upper_bound,
            color="gray",
            alpha=0.15,
            label=f"Saturation range ({self.lower_bound:.0%}-{self.upper_bound:.0%})",
        )
        plt.axhline(0.5, color="red", linestyle="--", alpha=0.5)
        if self.saturated and self.saturation_onset_generation is not None:
            plt.axvline(
                self.saturation_onset_generation,
                color="green",
                linestyle="-.",
                label=f"Saturation onset: Gen {self.saturation_onset_generation}",
            )
        if self.saturated and self.saturation_confirmation_generation is not None:
            plt.axvline(
                self.saturation_confirmation_generation,
                color="darkgreen",
                linestyle=":",
                label=f"Saturation confirmed: Gen {self.saturation_confirmation_generation}",
            )
        plt.title(f"Fixed-Protocol Saturation - {game_name}")
        plt.xlabel("Generation")
        plt.ylabel("Score rate")
        plt.ylim(-0.05, 1.05)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="best")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
