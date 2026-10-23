"""Evaluate a fixed anchor against history for all seeds and combine the plots.

The actual games are delegated to ``analyze_latest_vs_history.py`` so this
wrapper cannot silently change the established evaluation protocol.  Saved
per-seed comparisons are resumed automatically.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

import config
from analyze_latest_vs_history import _configure_plot_font
from experiment_utils import atomic_write_text


def _arguments():
    parser = argparse.ArgumentParser(
        description="Run fixed-anchor history evaluation for every seed."
    )
    parser.add_argument("--anchor-generation", default="latest")
    parser.add_argument("--step", type=int, default=config.checkpoint_interval())
    parser.add_argument("--start-generation", type=int, default=0)
    parser.add_argument("--end-generation", type=int, default=None)
    parser.add_argument("--games", type=int, default=config.NUM_EVAL_GAMES)
    parser.add_argument("--sims", type=int, default=config.NUM_MCTS_SIMS)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(config.SEEDS)
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Discard matching saved per-seed results and evaluate again.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Only rebuild the combined plot from completed per-seed JSON files.",
    )
    return parser.parse_args()


def _validate(args):
    if args.step <= 0:
        raise ValueError("--step must be positive")
    if args.start_generation < 0:
        raise ValueError("--start-generation cannot be negative")
    if args.end_generation is not None and args.end_generation < args.start_generation:
        raise ValueError("--end-generation must not be smaller than --start-generation")
    if args.games <= 0 or args.games % 2:
        raise ValueError("--games must be a positive even number")
    if args.sims <= 0:
        raise ValueError("--sims must be positive")
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        raise ValueError("--seeds must be a non-empty list without duplicates")
    unknown = sorted(set(args.seeds) - set(config.SEEDS))
    if unknown:
        raise ValueError(f"Unregistered seeds {unknown}; allowed: {config.SEEDS}")


def _run_dir(base_dir, seed):
    return base_dir / "experiments" / config.experiment_name(seed=seed)


def _checkpoint_generations(run_dir):
    result = []
    for path in run_dir.glob("checkpoint_*.pth.tar"):
        match = re.fullmatch(r"checkpoint_(\d+)\.pth\.tar", path.name)
        if match:
            result.append(int(match.group(1)))
    return sorted(result)


def _resolve_anchor(value, run_dirs):
    available = {
        seed: _checkpoint_generations(run_dir)
        for seed, run_dir in run_dirs.items()
    }
    empty = [seed for seed, generations in available.items() if not generations]
    if empty:
        raise FileNotFoundError(f"No checkpoints found for seeds {empty}")
    if str(value).lower() == "latest":
        latest = {seed: generations[-1] for seed, generations in available.items()}
        if len(set(latest.values())) != 1:
            raise ValueError(
                f"Latest generation differs by seed: {latest}. Specify one generation."
            )
        return next(iter(latest.values()))
    try:
        anchor = int(value)
    except ValueError as exc:
        raise ValueError("--anchor-generation must be an integer or 'latest'") from exc
    missing = [seed for seed, generations in available.items() if anchor not in generations]
    if missing:
        raise FileNotFoundError(
            f"checkpoint_{anchor}.pth.tar is missing for seeds {missing}"
        )
    return anchor


def _evaluate_seeds(base_dir, args, anchor):
    analyzer = base_dir / "analyze_latest_vs_history.py"
    for index, seed in enumerate(args.seeds, start=1):
        print(f"\n=== seed {seed} ({index}/{len(args.seeds)}) ===", flush=True)
        command = [
            sys.executable,
            "-B",
            str(analyzer),
            "--anchor-generation", str(anchor),
            "--start-generation", str(args.start_generation),
            "--step", str(args.step),
            "--games", str(args.games),
            "--sims", str(args.sims),
        ]
        if args.end_generation is not None:
            command.extend(["--end-generation", str(args.end_generation)])
        if args.force:
            command.append("--force")
        environment = os.environ.copy()
        environment["AZ_SEED"] = str(seed)
        subprocess.run(command, cwd=base_dir, env=environment, check=True)


def _load_results(run_dirs, seeds, anchor):
    datasets = {}
    for seed in seeds:
        path = (
            run_dirs[seed] / "evaluations"
            / f"latest_vs_history_anchor_{anchor:06d}.json"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation JSON is missing for seed {seed}: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not data.get("complete"):
            completed = len(data.get("records", []))
            expected = len(data.get("analysis_config", {}).get("target_generations", []))
            raise ValueError(
                f"Seed {seed} evaluation is incomplete ({completed}/{expected}): {path}"
            )
        datasets[seed] = data

    common_fields = (
        "anchor_generation", "target_generations", "start_generation",
        "end_generation", "num_games", "num_mcts_sims",
        "opening_random_moves", "colour_swapped_pairs", "score_rule",
        "equivalence_bounds", "confidence_z", "confidence_unit",
    )
    reference = datasets[seeds[0]]["analysis_config"]
    for seed in seeds[1:]:
        current = datasets[seed]["analysis_config"]
        different = [
            field for field in common_fields
            if current.get(field) != reference.get(field)
        ]
        if different:
            raise ValueError(f"Seed {seed} has incompatible settings: {different}")
    return datasets


def _records(data):
    return sorted(data["records"], key=lambda item: item["opponent_generation"])


def _write_csv(path, datasets, seeds):
    fields = [
        "seed", "anchor_generation", "opponent_generation", "anchor_wins",
        "opponent_wins", "draws", "total", "anchor_score_rate",
        "confidence_low", "confidence_high", "equivalent_to_anchor",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for seed in seeds:
        for record in _records(datasets[seed]):
            row = {field: record[field] for field in fields if field != "seed"}
            row["seed"] = seed
            writer.writerow(row)
    atomic_write_text(path, buffer.getvalue())


def _plot(path, datasets, seeds, anchor):
    _configure_plot_font()
    records = {seed: _records(datasets[seed]) for seed in seeds}
    x = np.asarray([
        item["opponent_generation"] for item in records[seeds[0]]
    ])
    colors = plt.get_cmap("tab10").colors

    fig, ax = plt.subplots(figsize=(13, 7.2))
    fig.suptitle(
        f"第{anchor}世代 対 第0～{anchor}世代：3 seedの学習推移",
        fontsize=17,
        fontweight="bold",
    )

    ax.axhspan(
        config.SATURATION_LOWER, config.SATURATION_UPPER,
        color="gray", alpha=0.14,
        label=(f"同等性範囲 {config.SATURATION_LOWER:.0%}–"
               f"{config.SATURATION_UPPER:.0%}"),
    )
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="50%")
    markers = ("o", "s", "^")
    for index, seed in enumerate(seeds):
        seed_records = records[seed]
        score = np.asarray([item["anchor_score_rate"] for item in seed_records])
        low = np.asarray([item["confidence_low"] for item in seed_records])
        high = np.asarray([item["confidence_high"] for item in seed_records])
        ax.errorbar(
            x, score, yerr=np.vstack((score - low, high - score)),
            color=colors[index], marker=markers[index % len(markers)],
            markersize=5, linewidth=1.8, capsize=2, alpha=0.9,
            label=f"seed {seed}（95% CI）",
        )
    ax.set_xlabel(f"対戦相手の世代（第{x.min()}～{x.max()}世代）")
    ax.set_ylabel(f"第{anchor}世代の評価スコア率")
    ax.set_xlim(x.min() - 0.25, x.max() + 0.25)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(x)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="best", ncol=2)

    fig.text(
        0.5, 0.012,
        f"各線は同じseedの第{anchor}世代を、そのseedの保存済み各世代と対戦させた結果。",
        ha="center", fontsize=9, color="#4b5563",
    )
    fig.tight_layout(rect=(0.02, 0.045, 0.99, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_outputs(base_dir, datasets, seeds, anchor):
    output_dir = (
        base_dir / "experiments"
        / (f"{config.GAME}_{config.SIZE}_{config.EXPERIMENT_TAG}_"
           f"{config.PROTOCOL_VERSION}_{config.IMPLEMENTATION_VERSION}_multiseed")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"latest_vs_history_anchor_{anchor:06d}_{len(seeds)}seeds"
    csv_path = output_dir / f"{stem}.csv"
    plot_path = output_dir / f"{stem}.png"
    _write_csv(csv_path, datasets, seeds)
    _plot(plot_path, datasets, seeds, anchor)
    return csv_path, plot_path


def main():
    args = _arguments()
    _validate(args)
    base_dir = Path(__file__).resolve().parent
    run_dirs = {seed: _run_dir(base_dir, seed) for seed in args.seeds}
    missing = [str(path) for path in run_dirs.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Experiment directories do not exist:\n" + "\n".join(missing))
    anchor = _resolve_anchor(args.anchor_generation, run_dirs)
    if not args.plot_only:
        _evaluate_seeds(base_dir, args, anchor)
    datasets = _load_results(run_dirs, args.seeds, anchor)
    csv_path, plot_path = _write_outputs(base_dir, datasets, args.seeds, anchor)
    print("\n=== Combined 3-seed outputs ===")
    print(f"CSV:  {csv_path}")
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()
