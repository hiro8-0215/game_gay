"""Aggregate saturation outcomes across Othello, Kalah, Connect Four and Hex."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_utils import atomic_json_dump, atomic_write_text


SEEDS = (42, 43, 44)
RAW_POSITIONS_PER_GENERATION = 25_000
CONDITIONS = (
    ("othello_4", "Othello 4x4", "othello_4_state_space_fixed_fixed-v4_perf-v1_seed{seed}"),
    ("hex_4", "Hex 4x4", "hex_4_state_space_fixed_fixed-v4_placement-v1_seed{seed}"),
    ("mancala_4", "Kalah(4,4)", "mancala_4_external_validity_mancala-v1_native-mcts-v2_seed{seed}"),
    ("connect4_7x6", "Connect Four 7x6", "connect4_7x6_state_space_fixed_fixed-v4_placement-v1_seed{seed}"),
    ("mancala_6", "Kalah(6,4)", "mancala_6_external_validity_mancala-v1_native-mcts-v2_seed{seed}"),
    ("othello_6", "Othello 6x6", "othello_6_state_space_fixed_fixed-v4_perf-v1_seed{seed}"),
    ("hex_6", "Hex 6x6", "hex_6_state_space_fixed_fixed-v4_placement-v1_seed{seed}"),
    ("othello_8", "Othello 8x8", "othello_8_state_space_fixed_fixed-v4_perf-v1_seed{seed}"),
    ("hex_8", "Hex 8x8", "hex_8_state_space_fixed_fixed-v4_placement-v1_seed{seed}"),
)


def _arguments():
    parser = argparse.ArgumentParser(
        description="Summarize all same-budget saturation results without pooling unlike definitions."
    )
    parser.add_argument(
        "--complexity-values",
        type=Path,
        help=(
            "Optional JSON with one sourced, common complexity definition and "
            "log10_values keyed by condition id."
        ),
    )
    return parser.parse_args()


def _read_seed(experiments: Path, pattern: str, seed: int) -> dict:
    run_dir = experiments / pattern.format(seed=seed)
    result_path = run_dir / "evaluations" / "saturation.json"
    if not result_path.is_file():
        return {
            "seed": seed,
            "status": "missing",
            "run_dir": str(run_dir),
            "saturation_onset_generation": None,
            "last_evaluated_generation": None,
        }
    with result_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records") or []
    last = max((int(item["generation"]) for item in records), default=None)
    onset = payload.get("saturation_onset_generation")
    if onset is None:
        onset = payload.get("saturation_generation")
    saturated = bool(payload.get("saturated")) and onset is not None
    return {
        "seed": seed,
        "status": "confirmed" if saturated else "right_censored",
        "run_dir": str(run_dir),
        "saturation_onset_generation": int(onset) if saturated else None,
        "saturation_confirmation_generation": (
            int(payload["saturation_confirmation_generation"])
            if payload.get("saturation_confirmation_generation") is not None
            else None
        ),
        "last_evaluated_generation": last,
        "cumulative_raw_positions_at_onset": (
            int(onset) * RAW_POSITIONS_PER_GENERATION if saturated else None
        ),
    }


def _condition_summary(identifier: str, label: str, pattern: str, experiments: Path) -> dict:
    runs = [_read_seed(experiments, pattern, seed) for seed in SEEDS]
    onsets = [
        run["saturation_onset_generation"]
        for run in runs
        if run["status"] == "confirmed"
    ]
    all_confirmed = len(onsets) == len(SEEDS)
    return {
        "id": identifier,
        "label": label,
        "run_pattern": pattern,
        "seed_results": runs,
        "all_seeds_confirmed": all_confirmed,
        "confirmed_seed_count": len(onsets),
        "saturation_onset_median": float(np.median(onsets)) if all_confirmed else None,
        "saturation_onset_min": min(onsets) if all_confirmed else None,
        "saturation_onset_max": max(onsets) if all_confirmed else None,
        "raw_positions_median": (
            float(np.median(onsets)) * RAW_POSITIONS_PER_GENERATION
            if all_confirmed
            else None
        ),
    }


def _complexity(path: Path | None, condition_ids: set[str]) -> dict | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    definition = str(payload.get("definition") or "").strip()
    citation = str(payload.get("citation") or "").strip()
    values = payload.get("log10_values") or {}
    missing = sorted(condition_ids - set(values))
    if not definition or not citation or missing:
        raise ValueError(
            "Complexity JSON requires definition, citation, and every condition; missing: "
            + ", ".join(missing)
        )
    parsed = {key: float(values[key]) for key in condition_ids}
    if any(not math.isfinite(value) for value in parsed.values()):
        raise ValueError("All log10 complexity values must be finite")
    return {"definition": definition, "citation": citation, "log10_values": parsed}


def _write_csv(path: Path, summaries: list[dict]) -> None:
    buffer = []
    header = [
        "condition_id",
        "condition",
        "seed",
        "status",
        "saturation_onset_generation",
        "saturation_confirmation_generation",
        "last_evaluated_generation",
        "cumulative_raw_positions_at_onset",
    ]
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=header)
    writer.writeheader()
    for summary in summaries:
        for run in summary["seed_results"]:
            writer.writerow({
                "condition_id": summary["id"],
                "condition": summary["label"],
                "seed": run["seed"],
                "status": run["status"],
                "saturation_onset_generation": run.get("saturation_onset_generation"),
                "saturation_confirmation_generation": run.get(
                    "saturation_confirmation_generation"
                ),
                "last_evaluated_generation": run.get("last_evaluated_generation"),
                "cumulative_raw_positions_at_onset": run.get(
                    "cumulative_raw_positions_at_onset"
                ),
            })
    buffer.append(stream.getvalue())
    atomic_write_text(path, "".join(buffer))


def _plot_categorical(path: Path, summaries: list[dict]) -> None:
    fig, axis = plt.subplots(figsize=(14, 7))
    labelled_seeds: set[int] = set()
    labelled_censor = False
    for x, summary in enumerate(summaries):
        for index, run in enumerate(summary["seed_results"]):
            offset = (index - 1) * 0.12
            if run["status"] == "confirmed":
                seed_label = (
                    f"seed {run['seed']}" if run["seed"] not in labelled_seeds else None
                )
                axis.scatter(
                    x + offset,
                    run["saturation_onset_generation"],
                    s=58,
                    label=seed_label,
                )
                labelled_seeds.add(run["seed"])
            elif run["status"] == "right_censored" and run["last_evaluated_generation"]:
                axis.scatter(
                    x + offset,
                    run["last_evaluated_generation"],
                    marker="^",
                    facecolors="none",
                    edgecolors="black",
                    s=64,
                    label="right-censored" if not labelled_censor else None,
                )
                labelled_censor = True
    axis.set_xticks(range(len(summaries)), [item["label"] for item in summaries], rotation=30, ha="right")
    axis.set_ylabel("Saturation onset generation")
    axis.set_title("Same-budget AlphaZero saturation comparison (three independent seeds)")
    axis.grid(True, axis="y", linestyle=":", alpha=0.6)
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_complexity(path: Path, summaries: list[dict], complexity: dict) -> None:
    complete = [summary for summary in summaries if summary["all_seeds_confirmed"]]
    if not complete:
        return
    fig, axis = plt.subplots(figsize=(10, 7))
    for summary in complete:
        x = complexity["log10_values"][summary["id"]]
        y = summary["saturation_onset_median"]
        low = y - summary["saturation_onset_min"]
        high = summary["saturation_onset_max"] - y
        axis.errorbar(x, y, yerr=[[low], [high]], fmt="o", capsize=4)
        axis.annotate(summary["label"], (x, y), xytext=(5, 5), textcoords="offset points")
    axis.set_xlabel(f"log10 complexity: {complexity['definition']}")
    axis.set_ylabel("Median saturation onset generation (range across seeds)")
    axis.set_title("Exploratory cross-game complexity comparison")
    axis.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    args = _arguments()
    base_dir = Path(__file__).resolve().parent
    experiments = base_dir / "experiments"
    output = experiments / "crossgame_comparison"
    output.mkdir(parents=True, exist_ok=True)
    summaries = [
        _condition_summary(identifier, label, pattern, experiments)
        for identifier, label, pattern in CONDITIONS
    ]
    complexity = _complexity(args.complexity_values, {item[0] for item in CONDITIONS})
    payload = {
        "schema_version": 1,
        "primary_outcome": "saturation onset generation and cumulative raw self-play positions",
        "raw_positions_per_generation": RAW_POSITIONS_PER_GENERATION,
        "pooling_warning": (
            "This is a descriptive cross-game comparison. Game rule, action-space, "
            "horizon and topology differ; do not interpret state-space size as the "
            "only causal variable. Kalah also uses a topology-matched MLP rather than "
            "the shared convolutional trunk."
        ),
        "complexity": complexity,
        "conditions": summaries,
    }
    atomic_json_dump(output / "crossgame_saturation_summary.json", payload)
    _write_csv(output / "crossgame_saturation_summary.csv", summaries)
    _plot_categorical(output / "crossgame_saturation_summary.png", summaries)
    if complexity is not None:
        _plot_complexity(output / "crossgame_complexity_scatter.png", summaries, complexity)
    print(f"Cross-game summary written to: {output}")
    if complexity is None:
        print(
            "No complexity regression was performed. Supply a sourced common-definition "
            "JSON via --complexity-values to create the exploratory complexity plot."
        )


if __name__ == "__main__":
    main()
