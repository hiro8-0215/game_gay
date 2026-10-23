"""Aggregate fixed-protocol Othello runs across board sizes and seeds."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
from experiment_utils import atomic_json_dump, atomic_write_text


RUN_PATTERN = re.compile(
    rf"^othello_(?P<size>\d+)_{re.escape(config.EXPERIMENT_TAG)}_"
    rf"{re.escape(config.PROTOCOL_VERSION)}_"
    rf"{re.escape(config.IMPLEMENTATION_VERSION)}_seed(?P<seed>\d+)$"
)


def _state_space_axis(path):
    if path is None:
        return {
            "definition": "ternary board-configuration upper bound: log10(3^(N^2)); not exact reachable states",
            "log10_values": {str(size): size * size * math.log10(3) for size in (4, 6, 8)},
        }
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "log10_values" not in data or "definition" not in data:
        raise ValueError("State-space JSON requires 'definition' and 'log10_values'")
    return data


def _load_metric_rows(run_dir):
    restart_path = run_dir / "best.pth.tar"
    if not restart_path.exists():
        return []
    checkpoint = torch.load(restart_path, map_location="cpu", weights_only=False)
    latest_committed = int(checkpoint.get("iteration") or 0)
    rows = []
    metric_dir = run_dir / "metrics"
    if metric_dir.exists():
        for path in sorted(metric_dir.glob("iteration_*.json")):
            with path.open("r", encoding="utf-8") as handle:
                row = json.load(handle)
            if latest_committed is None or int(row["iteration"]) <= latest_committed:
                rows.append(row)
    elif (run_dir / "metrics.jsonl").exists():
        with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if latest_committed is not None:
            rows = [row for row in rows if int(row["iteration"]) <= latest_committed]
    return sorted(rows, key=lambda row: int(row["iteration"]))


def _row_elapsed_seconds(row):
    """Prefer complete iteration wall time, with legacy-data fallback."""
    wall_seconds = row.get("iteration_wall_seconds")
    if wall_seconds is not None:
        return float(wall_seconds)
    return float(sum(
        float(row.get(field, 0.0) or 0.0)
        for field in (
            "selfplay_seconds",
            "archive_seconds",
            "training_seconds",
            "evaluation_seconds",
            "checkpoint_seconds",
        )
    ))


def _endpoint_totals(rows, endpoint_generation):
    rows_by_iteration = {int(row["iteration"]): row for row in rows}
    endpoint = rows_by_iteration[endpoint_generation]
    through_endpoint = [
        row for row in rows if int(row["iteration"]) <= endpoint_generation
    ]
    leaf_values = [row.get("nn_leaf_evaluations") for row in through_endpoint]
    cumulative_leaf = (
        None
        if any(value is None for value in leaf_values)
        else int(sum(leaf_values))
    )
    return {
        "raw_positions": int(endpoint["cumulative_used_positions"]),
        "optimizer_updates": int(endpoint["optimizer_updates"]),
        "nn_leaf_evaluations": cumulative_leaf,
        "seconds": float(sum(_row_elapsed_seconds(row) for row in through_endpoint)),
        "timing_incomplete_rows": sum(
            bool(row.get("timing_incomplete", False)) for row in through_endpoint
        ),
    }


def _summarize_run(run_dir, size, seed, state_axis):
    manifest_path = run_dir / "run_config.json"
    saturation_path = run_dir / "evaluations" / "saturation.json"
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    protocol = manifest.get("protocol", {})
    expected = config.protocol_dict(game="othello", size=size, seed=seed)
    if protocol != expected:
        raise ValueError(f"Protocol mismatch in {run_dir}")

    rows = _load_metric_rows(run_dir)
    if not rows:
        return None
    saturation = {}
    if saturation_path.exists():
        with saturation_path.open("r", encoding="utf-8") as handle:
            saturation = json.load(handle)
    saturation_onset = saturation.get(
        "saturation_onset_generation",
        saturation.get("saturation_generation"),
    )
    saturation_confirmation = saturation.get("saturation_confirmation_generation")
    if (
        saturation.get("saturated")
        and saturation_onset is not None
        and saturation_confirmation is None
    ):
        # Backward compatibility for fixed-v3 saturation files written before
        # onset and confirmation were persisted separately.
        saturation_confirmation = int(saturation_onset) + (
            config.SATURATION_CONSECUTIVE - 1
        ) * config.EVAL_INTERVAL
    rows_by_iteration = {int(row["iteration"]): row for row in rows}
    onset_committed = saturation_onset is not None and int(saturation_onset) in rows_by_iteration
    confirmation_committed = (
        saturation_confirmation is not None
        and int(saturation_confirmation) in rows_by_iteration
    )
    saturated = bool(saturation.get("saturated")) and onset_committed and confirmation_committed
    endpoint_generation = int(saturation_onset) if saturated else int(rows[-1]["iteration"])
    endpoint_totals = _endpoint_totals(rows, endpoint_generation)
    confirmation_totals = (
        _endpoint_totals(rows, int(saturation_confirmation)) if saturated else None
    )
    log_values = state_axis["log10_values"]
    if str(size) not in log_values:
        raise ValueError(f"No state-space value supplied for size {size}")
    return {
        "run": run_dir.name,
        "size": size,
        "seed": seed,
        "saturated": saturated,
        "censored": not saturated,
        "endpoint_generation": endpoint_generation,
        "saturation_generation": int(saturation_onset) if saturated else None,
        "saturation_onset_generation": int(saturation_onset) if saturated else None,
        "saturation_confirmation_generation": (
            int(saturation_confirmation) if saturated else None
        ),
        "log10_state_space": float(log_values[str(size)]),
        "cumulative_raw_positions": endpoint_totals["raw_positions"],
        "cumulative_optimizer_updates": endpoint_totals["optimizer_updates"],
        "cumulative_nn_leaf_evaluations": endpoint_totals["nn_leaf_evaluations"],
        "cumulative_measured_seconds": endpoint_totals["seconds"],
        "timing_incomplete_rows": endpoint_totals["timing_incomplete_rows"],
        "confirmation_cumulative_raw_positions": (
            confirmation_totals["raw_positions"] if confirmation_totals else None
        ),
        "confirmation_cumulative_optimizer_updates": (
            confirmation_totals["optimizer_updates"] if confirmation_totals else None
        ),
        "confirmation_cumulative_nn_leaf_evaluations": (
            confirmation_totals["nn_leaf_evaluations"] if confirmation_totals else None
        ),
        "confirmation_cumulative_measured_seconds": (
            confirmation_totals["seconds"] if confirmation_totals else None
        ),
    }


def _regression(records):
    expected = {(size, seed) for size in (4, 6, 8) for seed in config.SEEDS}
    by_condition = {(record["size"], record["seed"]): record for record in records}
    missing = sorted(expected.difference(by_condition))
    if missing:
        return {
            "status": "not_fit",
            "reason": "The complete 4/6/8 x configured-seed design is required.",
            "missing_runs": [
                {"size": size, "seed": seed} for size, seed in missing
            ],
        }
    censored = sorted(
        condition for condition in expected if not by_condition[condition]["saturated"]
    )
    if censored:
        return {
            "status": "not_fit",
            "reason": "All planned runs must have confirmed saturation before regression.",
            "censored_runs": [
                {"size": size, "seed": seed} for size, seed in censored
            ],
        }

    size_means = []
    for size in (4, 6, 8):
        group = [by_condition[(size, seed)] for seed in config.SEEDS]
        size_means.append({
            "size": size,
            "log10_state_space": float(group[0]["log10_state_space"]),
            "mean_cumulative_raw_positions": float(np.mean([
                record["cumulative_raw_positions"] for record in group
            ])),
            "seed_sd_cumulative_raw_positions": float(np.std([
                record["cumulative_raw_positions"] for record in group
            ], ddof=1)) if len(group) > 1 else 0.0,
        })
    x = np.asarray([item["log10_state_space"] for item in size_means], dtype=float)
    y = np.asarray([item["mean_cumulative_raw_positions"] for item in size_means], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    residual = float(np.sum((y - predicted) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "status": "fit",
        "model": "OLS: size-level mean cumulative_raw_positions ~ log10_state_space",
        "all_planned_runs_saturated": True,
        "n_sizes": len(size_means),
        "n_runs": len(expected),
        "size_means": size_means,
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": None if total == 0 else float(1 - residual / total),
        "warning": "Exploratory fit with only three independent board-size levels; seed repeats estimate within-size variation, not additional state-space levels.",
    }


def _plot(records, output_path, state_definition):
    fields = [
        ("cumulative_raw_positions", "Raw self-play positions", 1e6, "millions"),
        ("cumulative_optimizer_updates", "Optimizer updates", 1e3, "thousands"),
        ("cumulative_nn_leaf_evaluations", "NN leaf evaluations", 1e6, "millions"),
        ("cumulative_measured_seconds", "Measured compute time", 3600, "hours"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True)
    for ax, (field, title, divisor, unit) in zip(axes.flat, fields):
        for record in records:
            value = record[field]
            if value is None:
                continue
            marker = "o" if record["saturated"] else "^"
            face = None if record["saturated"] else "none"
            ax.scatter(
                record["log10_state_space"], value / divisor,
                marker=marker, facecolors=face, edgecolors=f"C{config.SEEDS.index(record['seed'])}",
                color=f"C{config.SEEDS.index(record['seed'])}", alpha=0.85,
            )
        for size in sorted({record["size"] for record in records}):
            group = [record for record in records if record["size"] == size and record["saturated"] and record[field] is not None]
            if not group:
                continue
            x = group[0]["log10_state_space"]
            values = np.asarray([record[field] / divisor for record in group], dtype=float)
            error = values.std(ddof=1) if len(values) > 1 else 0.0
            ax.errorbar(x, values.mean(), yerr=error, fmt="s", color="black", capsize=4, zorder=5)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(True, linestyle=":", alpha=0.5)
    for ax in axes[-1]:
        ax.set_xlabel("log10(state-space value)")
    fig.suptitle("Fixed-Protocol Othello Saturation Scaling\n" + state_definition, fontsize=12)
    fig.text(0.5, 0.01, "circles: saturated runs; hollow triangles: right-censored endpoints; black squares: saturated mean ± SD", ha="center")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments-dir", type=Path, default=Path(__file__).resolve().parent / "experiments")
    parser.add_argument("--state-space-values", type=Path, default=None)
    args = parser.parse_args()
    state_axis = _state_space_axis(args.state_space_values)
    records = []
    if args.experiments_dir.exists():
        for run_dir in sorted(args.experiments_dir.iterdir()):
            match = RUN_PATTERN.match(run_dir.name)
            if not match or not run_dir.is_dir():
                continue
            record = _summarize_run(
                run_dir,
                int(match.group("size")),
                int(match.group("seed")),
                state_axis,
            )
            if record:
                records.append(record)
    output = {
        "protocol_version": config.PROTOCOL_VERSION,
        "state_space_axis": state_axis,
        "records": records,
        "regression": _regression(records),
    }
    atomic_json_dump(args.experiments_dir / "scaling_summary.json", output)

    csv_buffer = io.StringIO()
    if records:
        writer = csv.DictWriter(csv_buffer, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    atomic_write_text(args.experiments_dir / "scaling_summary.csv", csv_buffer.getvalue())
    if records:
        _plot(records, args.experiments_dir / "scaling_summary.png", state_axis["definition"])
    print(f"Aggregated {len(records)} runs into {args.experiments_dir}")


if __name__ == "__main__":
    main()
