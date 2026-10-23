"""Plot first/second-player win rates from an existing anchor-evaluation JSON.

This script is deliberately read-only with respect to evaluation data: it never
loads a model and never plays additional games.  It only redraws statistics that
``analyze_latest_vs_history.py`` has already stored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


_REQUIRED_RECORD_FIELDS = {
    "opponent_generation",
    "anchor_wins",
    "opponent_wins",
    "draws",
    "total",
    "anchor_score_rate",
    "confidence_low",
    "confidence_high",
    "anchor_wins_as_first",
    "anchor_wins_as_second",
    "opponent_wins_as_first",
    "opponent_wins_as_second",
    "draws_anchor_first",
    "draws_anchor_second",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "保存済みの固定アンカー評価JSONから、先手・後手勝率を含むグラフを再描画します。"
            "追加対局は行いません。"
        )
    )
    parser.add_argument("json_path", type=Path, help="保存済み評価JSON")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="出力PNG（省略時は実験フォルダ直下に自動生成）",
    )
    return parser.parse_args()


def _configure_plot_font() -> None:
    try:
        from matplotlib import font_manager

        for candidate in (
            Path("C:/Windows/Fonts/YuGothM.ttc"),
            Path("C:/Windows/Fonts/meiryo.ttc"),
        ):
            if candidate.exists():
                font_manager.fontManager.addfont(str(candidate))
                plt.rcParams["font.family"] = font_manager.FontProperties(
                    fname=str(candidate)
                ).get_name()
                break
    except Exception:
        pass
    plt.rcParams["axes.unicode_minus"] = False


def _load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation JSON does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not data.get("records"):
        raise ValueError(f"Evaluation JSON has no records: {path}")
    missing = _REQUIRED_RECORD_FIELDS.difference(data["records"][0])
    if missing:
        raise ValueError(
            "This evaluation predates first/second-player counters; "
            f"missing fields: {', '.join(sorted(missing))}"
        )
    return data


def _default_output(json_path: Path, data: dict) -> Path:
    anchor = int(data["analysis_config"]["anchor_generation"])
    tag = data["analysis_config"].get("analysis_tag")
    suffix = f"_{tag}" if tag else ""
    # Evaluation JSONs normally live in <run>/evaluations/; put figures beside
    # the original latest-vs-history PNG in <run>/.
    output_dir = json_path.parent.parent if json_path.parent.name == "evaluations" else json_path.parent
    return output_dir / (
        f"latest_vs_history_anchor_{anchor:06d}{suffix}_with_first_second_rates.png"
    )


def _plot(output: Path, data: dict) -> None:
    _configure_plot_font()
    records = sorted(data["records"], key=lambda item: item["opponent_generation"])
    analysis = data["analysis_config"]
    anchor = int(analysis["anchor_generation"])

    x = np.asarray([record["opponent_generation"] for record in records])
    score = np.asarray([record["anchor_score_rate"] for record in records])
    low = np.asarray([record["confidence_low"] for record in records])
    high = np.asarray([record["confidence_high"] for record in records])
    total = np.asarray([record["total"] for record in records], dtype=float)
    wins = np.asarray([record["anchor_wins"] for record in records]) / total
    losses = np.asarray([record["opponent_wins"] for record in records]) / total
    draws = np.asarray([record["draws"] for record in records]) / total

    anchor_wins_first = np.asarray(
        [record["anchor_wins_as_first"] for record in records], dtype=float
    )
    anchor_wins_second = np.asarray(
        [record["anchor_wins_as_second"] for record in records], dtype=float
    )
    first_games = anchor_wins_first + np.asarray(
        [
            record["opponent_wins_as_second"] + record["draws_anchor_first"]
            for record in records
        ],
        dtype=float,
    )
    second_games = anchor_wins_second + np.asarray(
        [
            record["opponent_wins_as_first"] + record["draws_anchor_second"]
            for record in records
        ],
        dtype=float,
    )
    if np.any(first_games <= 0) or np.any(second_games <= 0):
        raise ValueError("First/second-player game totals must be positive")
    first_win_rate = anchor_wins_first / first_games
    second_win_rate = anchor_wins_second / second_games

    fig, axes = plt.subplots(3, 1, figsize=(13, 14), sharex=True)
    status = "完了" if data.get("complete") else "途中結果"
    fig.suptitle(
        f"固定アンカー評価：第{anchor}世代 対 学習履歴（{status}）\n"
        "保存済み対戦の先手・後手勝率を追加",
        fontsize=17,
        fontweight="bold",
    )

    equivalence_lower, equivalence_upper = analysis.get(
        "equivalence_bounds", (0.45, 0.55)
    )
    ax = axes[0]
    ax.axhspan(
        equivalence_lower,
        equivalence_upper,
        color="gray",
        alpha=0.16,
        label=f"同等性範囲 {equivalence_lower:.0%}–{equivalence_upper:.0%}",
    )
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="50%")
    ax.errorbar(
        x,
        score,
        yerr=np.vstack((score - low, high - score)),
        color="#1769aa",
        marker="o",
        markersize=4,
        linewidth=1.8,
        capsize=2,
        label=f"第{anchor}世代の評価スコア率（95% CI）",
    )
    onset = data.get("anchor_equivalence_onset_generation")
    confirmation = data.get("anchor_equivalence_confirmation_generation")
    if onset is not None:
        ax.axvline(
            onset,
            color="green",
            linestyle=":",
            linewidth=1.6,
            label=f"固定アンカー同等性の起点：第{onset}世代",
        )
    if confirmation is not None:
        ax.axvline(
            confirmation,
            color="darkgreen",
            linestyle="--",
            linewidth=1.4,
            label=f"固定アンカー同等性の確認：第{confirmation}世代",
        )
    ax.set_ylabel("アンカーの評価スコア率")
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")

    ax = axes[1]
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="50%")
    ax.plot(
        x,
        first_win_rate,
        color="#f28e2b",
        marker="o",
        linewidth=2.0,
        label=f"第{anchor}世代の先手勝率（各比較 {int(first_games[0])}局）",
    )
    ax.plot(
        x,
        second_win_rate,
        color="#59a14f",
        marker="s",
        linewidth=2.0,
        label=f"第{anchor}世代の後手勝率（各比較 {int(second_games[0])}局）",
    )
    ax.set_ylabel(f"第{anchor}世代の勝率")
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")

    ax = axes[2]
    ax.stackplot(
        x,
        wins,
        losses,
        draws,
        labels=[f"第{anchor}世代の勝利", "過去世代の勝利", "引き分け"],
        colors=["#4e79a7", "#e15759", "#bab0ac"],
        alpha=0.88,
    )
    ax.set_xlabel("対戦相手の世代")
    ax.set_ylabel(f"{analysis['num_games']}局中の割合")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")

    fig.text(
        0.5,
        0.012,
        "保存済み対戦結果のみを再集計（追加対局なし）。先手・後手は第"
        f"{anchor}世代側の手番。",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0.02, 0.035, 0.99, 0.955))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", output.resolve())
    print("Opponent  First-player win rate  Second-player win rate")
    for generation, first_rate, second_rate in zip(x, first_win_rate, second_win_rate):
        print(f"{generation:>8}  {first_rate:>21.1%}  {second_rate:>22.1%}")


def main() -> None:
    args = _parse_args()
    json_path = args.json_path.resolve()
    data = _load(json_path)
    output = args.output.resolve() if args.output else _default_output(json_path, data)
    _plot(output, data)


if __name__ == "__main__":
    main()
