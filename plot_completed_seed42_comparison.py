"""Plot all completed seed-42 fixed-anchor evaluations on shared axes.

This script is plot-only: it never runs additional games.  It reads the
already completed evaluation JSON files and writes one comparison PNG plus a
CSV containing the plotted records.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from analyze_latest_vs_history import _configure_plot_font


@dataclass(frozen=True)
class EvaluationSpec:
    key: str
    label: str
    run_name: str
    anchor_generation: int


BASE_SPECS = (
    EvaluationSpec(
        "othello4",
        "Othello 4×4",
        "othello_4_state_space_fixed_fixed-v4_perf-v1_seed42",
        20,
    ),
    EvaluationSpec(
        "othello6",
        "Othello 6×6",
        "othello_6_state_space_fixed_fixed-v4_perf-v1_seed42",
        150,
    ),
    EvaluationSpec(
        "othello8",
        "Othello 8×8",
        "othello_8_state_space_fixed_fixed-v4_perf-v1_seed42",
        500,
    ),
    EvaluationSpec(
        "mancala4",
        "Kalah（マンカラ）4穴",
        "mancala_4_external_validity_mancala-v1_native-mcts-v2_seed42",
        200,
    ),
    EvaluationSpec(
        "mancala6",
        "Kalah（マンカラ）6穴",
        "mancala_6_external_validity_mancala-v1_native-mcts-v2_seed42",
        140,
    ),
    EvaluationSpec(
        "connect4",
        "Connect Four 7×6",
        "connect4_7x6_state_space_fixed_fixed-v4_placement-v1_seed42",
        150,
    ),
    EvaluationSpec(
        "hex4",
        "Hex 4×4",
        "hex_4_state_space_fixed_fixed-v4_placement-v1_seed42",
        40,
    ),
    EvaluationSpec(
        "hex6",
        "Hex 6×6",
        "hex_6_state_space_fixed_fixed-v4_placement-v1_seed42",
        200,
    ),
)


def _arguments() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot completed seed-42 fixed-anchor evaluations together."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=base_dir / "experiments",
    )
    parser.add_argument(
        "--connect4-anchor",
        type=int,
        default=150,
        help="Connect Four anchor generation to use (default: 150).",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help=(
            "Comma-separated condition keys to plot. Available keys: "
            + ", ".join(spec.key for spec in BASE_SPECS)
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "experiments" / "completed_seed42_comparison.png",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=base_dir / "experiments" / "completed_seed42_comparison.csv",
    )
    return parser.parse_args()


def _specs(
    connect4_anchor: int, conditions: str | None = None
) -> tuple[EvaluationSpec, ...]:
    if connect4_anchor < 0:
        raise ValueError("--connect4-anchor cannot be negative")
    specs = tuple(
        EvaluationSpec(spec.key, spec.label, spec.run_name, connect4_anchor)
        if spec.key == "connect4"
        else spec
        for spec in BASE_SPECS
    )
    if conditions is None:
        return specs

    requested = [key.strip() for key in conditions.split(",") if key.strip()]
    if not requested:
        raise ValueError("--conditions must contain at least one condition key")
    known = {spec.key for spec in specs}
    unknown = sorted(set(requested) - known)
    if unknown:
        raise ValueError(
            f"Unknown condition key(s): {', '.join(unknown)}; "
            f"available: {', '.join(sorted(known))}"
        )
    requested_set = set(requested)
    return tuple(spec for spec in specs if spec.key in requested_set)


def _load_completed(
    experiments_dir: Path, specs: tuple[EvaluationSpec, ...]
) -> list[tuple[EvaluationSpec, dict]]:
    datasets: list[tuple[EvaluationSpec, dict]] = []
    missing: list[Path] = []
    incomplete: list[Path] = []

    for spec in specs:
        path = (
            experiments_dir
            / spec.run_name
            / "evaluations"
            / f"latest_vs_history_anchor_{spec.anchor_generation:06d}.json"
        )
        if not path.is_file():
            missing.append(path)
            continue
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not payload.get("complete"):
            incomplete.append(path)
            continue

        records = payload.get("records", [])
        if not records:
            incomplete.append(path)
            continue
        record_anchors = {int(record["anchor_generation"]) for record in records}
        if record_anchors != {spec.anchor_generation}:
            raise ValueError(
                f"Unexpected anchor generation in {path}: {sorted(record_anchors)}"
            )
        datasets.append((spec, payload))

    for path in missing:
        print(f"SKIP missing evaluation: {path}")
    for path in incomplete:
        print(f"SKIP incomplete evaluation: {path}")
    if not datasets:
        raise FileNotFoundError("No completed evaluation JSON files were found")
    return datasets


def _records(payload: dict) -> list[dict]:
    return sorted(payload["records"], key=lambda row: row["opponent_generation"])


def _write_csv(path: Path, datasets: list[tuple[EvaluationSpec, dict]]) -> None:
    fieldnames = (
        "condition",
        "run_name",
        "anchor_generation",
        "opponent_generation",
        "anchor_score_rate",
        "confidence_low",
        "confidence_high",
        "equivalent_to_anchor",
        "anchor_wins",
        "opponent_wins",
        "draws",
        "total",
        "saturation_onset_generation",
        "saturation_confirmation_generation",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for spec, payload in datasets:
            onset = payload.get("anchor_equivalence_onset_generation")
            confirmation = payload.get("anchor_equivalence_confirmation_generation")
            for record in _records(payload):
                writer.writerow(
                    {
                        "condition": spec.label,
                        "run_name": spec.run_name,
                        "anchor_generation": spec.anchor_generation,
                        "opponent_generation": record["opponent_generation"],
                        "anchor_score_rate": record["anchor_score_rate"],
                        "confidence_low": record["confidence_low"],
                        "confidence_high": record["confidence_high"],
                        "equivalent_to_anchor": record["equivalent_to_anchor"],
                        "anchor_wins": record["anchor_wins"],
                        "opponent_wins": record["opponent_wins"],
                        "draws": record["draws"],
                        "total": record["total"],
                        "saturation_onset_generation": onset,
                        "saturation_confirmation_generation": confirmation,
                    }
                )


def _score_at_generation(records: list[dict], generation: int) -> float | None:
    for record in records:
        if int(record["opponent_generation"]) == int(generation):
            return float(record["anchor_score_rate"])
    return None


def _plot(
    path: Path,
    datasets: list[tuple[EvaluationSpec, dict]],
) -> None:
    _configure_plot_font()
    colors = plt.get_cmap("tab10").colors
    markers = ("o", "s", "^", "D", "P", "X", "v")

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 10.5))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.22, hspace=0.34)
    fig.suptitle(
        "検証完了条件の固定アンカー評価比較（seed 42）",
        fontsize=18,
        fontweight="bold",
    )

    for axis, x_limit, panel_title in (
        (axes[0], None, "全世代"),
        (axes[1], 150, "第0～150世代の拡大"),
    ):
        axis.axhspan(0.45, 0.55, color="gray", alpha=0.14, label="同等性範囲 45%–55%")
        axis.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="50%")

        for index, (spec, payload) in enumerate(datasets):
            records = _records(payload)
            if x_limit is not None:
                records = [
                    record
                    for record in records
                    if int(record["opponent_generation"]) <= x_limit
                ]
            if not records:
                continue
            x_values = [int(record["opponent_generation"]) for record in records]
            y_values = [float(record["anchor_score_rate"]) for record in records]
            onset = payload.get("anchor_equivalence_onset_generation")
            legend_label = f"{spec.label}｜固定{spec.anchor_generation}・飽和{onset}"
            mark_every = max(1, len(records) // 16)
            axis.plot(
                x_values,
                y_values,
                color=colors[index % len(colors)],
                marker=markers[index % len(markers)],
                markevery=mark_every,
                markersize=4.2,
                linewidth=1.7,
                label=legend_label,
            )

            if onset is not None and (x_limit is None or int(onset) <= x_limit):
                onset_score = _score_at_generation(_records(payload), int(onset))
                if onset_score is not None:
                    axis.scatter(
                        [int(onset)],
                        [onset_score],
                        color=colors[index % len(colors)],
                        marker="*",
                        s=105,
                        zorder=5,
                        edgecolors="none",
                    )

        axis.set_title(panel_title)
        axis.set_xlabel("対戦相手モデルの世代")
        axis.set_ylabel("固定アンカーの評価スコア率")
        axis.set_ylim(0.4, 1.01)
        if x_limit is not None:
            axis.set_xlim(0, x_limit)
        else:
            maximum = max(spec.anchor_generation for spec, _ in datasets)
            axis.set_xlim(0, maximum)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(),
        unique.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=3,
        frameon=True,
    )
    fig.text(
        0.5,
        0.018,
        "各点は保存済み1000局評価。★は固定アンカー同等性の起点。"
        "Connect Fourは第150世代を使用。",
        ha="center",
        color="dimgray",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _arguments()
    specs = _specs(args.connect4_anchor, args.conditions)
    datasets = _load_completed(args.experiments_dir.resolve(), specs)
    _write_csv(args.csv_output.resolve(), datasets)
    _plot(args.output.resolve(), datasets)

    print(f"Plotted {len(datasets)} completed conditions:")
    for spec, payload in datasets:
        print(
            f"  {spec.key}: anchor={spec.anchor_generation}, "
            f"onset={payload.get('anchor_equivalence_onset_generation')}, "
            f"confirmation={payload.get('anchor_equivalence_confirmation_generation')}"
        )
    print(f"PNG: {args.output.resolve()}")
    print(f"CSV: {args.csv_output.resolve()}")


if __name__ == "__main__":
    main()
