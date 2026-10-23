"""Evaluate one fixed anchor checkpoint against the complete training history.

This is the post-hoc complement to the rolling ``generation t vs t-10``
saturation check.  The anchor (normally the final generation) is kept fixed,
and every selected historical checkpoint is evaluated with the same paired
openings, colour swaps, MCTS budget and scoring rule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

try:
    import coloredlogs
except ImportError:
    coloredlogs = None

import config
from evaluation import evaluate_pair
from experiment_utils import ExperimentLock, atomic_json_dump, atomic_write_text


log = logging.getLogger(__name__)
if coloredlogs is not None:
    coloredlogs.install(level="INFO")
else:
    logging.basicConfig(level=logging.INFO)


def _arguments():
    parser = argparse.ArgumentParser(
        description="Compare a fixed final/anchor model with historical checkpoints."
    )
    parser.add_argument(
        "--anchor-generation",
        default="latest",
        help="Fixed checkpoint generation, or 'latest' (default: latest).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=config.checkpoint_interval(),
        help=(
            "Historical checkpoint interval "
            f"(default: {config.checkpoint_interval()})."
        ),
    )
    parser.add_argument("--start-generation", type=int, default=0)
    parser.add_argument(
        "--end-generation",
        type=int,
        default=None,
        help="Last historical generation; defaults to the anchor generation.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=config.NUM_EVAL_GAMES,
        help=f"Paired evaluation games per comparison (default: {config.NUM_EVAL_GAMES}).",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=config.NUM_MCTS_SIMS,
        help=f"MCTS simulations per move (default: {config.NUM_MCTS_SIMS}).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Experiment directory; defaults to experiments/<configured run name>.",
    )
    parser.add_argument(
        "--analysis-tag",
        default=None,
        help=(
            "Optional output suffix for a supplemental analysis (letters, numbers, "
            "underscores and hyphens only). The untagged output remains the primary analysis."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Discard the matching saved analysis and evaluate all selected pairs again.",
    )
    return parser.parse_args()


def _available_checkpoints(run_dir):
    checkpoints = {}
    for path in run_dir.glob("checkpoint_*.pth.tar"):
        match = re.fullmatch(r"checkpoint_(\d+)\.pth\.tar", path.name)
        if match:
            checkpoints[int(match.group(1))] = path
    return checkpoints


def _resolve_anchor(value, checkpoints):
    if str(value).lower() == "latest":
        return max(checkpoints)
    try:
        generation = int(value)
    except ValueError as exc:
        raise ValueError("--anchor-generation must be an integer or 'latest'") from exc
    if generation not in checkpoints:
        raise FileNotFoundError(f"checkpoint_{generation}.pth.tar does not exist")
    return generation


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _score_confidence_interval(pair_scores, z=1.96):
    scores = np.asarray(pair_scores, dtype=np.float64)
    if len(scores) <= 1:
        return 0.0, 1.0
    mean = float(scores.mean())
    margin = float(z * scores.std(ddof=1) / math.sqrt(len(scores)))
    return max(0.0, mean - margin), min(1.0, mean + margin)


def _normalized_analysis_tag(value):
    if value is None:
        return None
    tag = str(value).strip()
    if not tag or re.fullmatch(r"[A-Za-z0-9_-]+", tag) is None:
        raise ValueError(
            "--analysis-tag must contain only letters, numbers, underscores or hyphens"
        )
    return tag


def _game_and_network():
    if config.GAME == "othello":
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper
        return OthelloGame(config.SIZE), NNetWrapper
    from mancala.MancalaGame import MancalaGame
    from mancala.pytorch.NNet import NNetWrapper
    return MancalaGame(config.SIZE), NNetWrapper


def _validate_evaluation_identity(base_dir, manifest):
    critical_sources = [
        "config.py",
        "MCTS.py",
        "Game.py",
        "NeuralNet.py",
        "utils.py",
        "evaluation.py",
    ]
    if config.GAME == "othello":
        critical_sources.extend([
            "othello_mcts.cpp",
            "othello/OthelloGame.py",
            "othello/OthelloLogic.py",
            "othello/pytorch/OthelloNNet.py",
            "othello/pytorch/NNet.py",
        ])
    else:
        critical_sources.extend([
            "mancala/MancalaGame.py",
            "mancala/MancalaLogic.py",
            "mancala/pytorch/MancalaNNet.py",
            "mancala/pytorch/NNet.py",
        ])

    recorded_hashes = manifest.get("source_hashes", {})
    mismatches = []
    for relative in critical_sources:
        source = base_dir / relative
        if not source.is_file() or recorded_hashes.get(relative) != _sha256(source):
            mismatches.append(relative)

    if config.GAME == "othello":
        import fast_mcts
        native = manifest.get("native_module") or {}
        native_path = Path(fast_mcts.__file__).resolve()
        if (
            native.get("name") != native_path.name
            or native.get("sha256") != _sha256(native_path)
            or native.get("embedded_source_sha256")
            != getattr(fast_mcts, "source_sha256", None)
        ):
            mismatches.append(native_path.name)

    if mismatches:
        raise ValueError(
            "Evaluation implementation differs from the saved run manifest: "
            + ", ".join(mismatches)
        )


def _analysis_config(
    anchor,
    anchor_hash,
    targets,
    effective_end,
    run_manifest_hash,
    analysis_source_hash,
    args,
):
    payload = {
        "analysis_version": "latest-vs-history-v2",
        "analysis_source_sha256": analysis_source_hash,
        "run_manifest_sha256": run_manifest_hash,
        "anchor_generation": anchor,
        "anchor_checkpoint_sha256": anchor_hash,
        "target_generations": targets,
        "step": args.step,
        "start_generation": args.start_generation,
        "end_generation": effective_end,
        "num_games": args.games,
        "num_mcts_sims": args.sims,
        "opening_random_moves": config.EVAL_OPENING_RANDOM_MOVES,
        "opening_seed": config.SEED + 9_000_000,
        "colour_swapped_pairs": True,
        "score_rule": "win=1, draw=0.5, loss=0",
        "equivalence_bounds": [config.SATURATION_LOWER, config.SATURATION_UPPER],
        "equivalence_consecutive": config.FIXED_ANCHOR_CONSECUTIVE,
        "self_comparison_excluded_from_onset": True,
        "confidence_z": config.CONFIDENCE_Z,
        "confidence_unit": "paired_opening_cluster",
    }
    analysis_tag = _normalized_analysis_tag(args.analysis_tag)
    if analysis_tag is not None:
        payload["analysis_tag"] = analysis_tag
    return payload


def _load_or_initialize(path, analysis_config, force):
    if force or not path.exists():
        return {
            "protocol": config.protocol_dict(),
            "analysis_config": analysis_config,
            "records": [],
            "complete": False,
            "anchor_equivalence_onset_generation": None,
            "anchor_equivalence_confirmation_generation": None,
        }
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("protocol") != config.protocol_dict():
        raise ValueError(f"Saved analysis protocol does not match the current run: {path}")
    if data.get("analysis_config") != analysis_config:
        raise ValueError(
            f"Saved analysis settings differ: {path}. Use the matching settings or --force."
        )
    return data


def _update_summary(data):
    targets = data["analysis_config"]["target_generations"]
    records = sorted(data["records"], key=lambda record: record["opponent_generation"])
    data["records"] = records
    data["complete"] = {record["opponent_generation"] for record in records} == set(targets)
    data["anchor_equivalence_onset_generation"] = None
    data["anchor_equivalence_confirmation_generation"] = None
    if data["complete"]:
        # The anchor-vs-itself point is deterministically 50% with zero
        # variance, so allowing it to qualify would create a false late onset
        # from just one preceding result.  Require a full historical window.
        anchor = data["analysis_config"]["anchor_generation"]
        historical = [
            record for record in records
            if record["opponent_generation"] != anchor
        ]
        consecutive = data["analysis_config"]["equivalence_consecutive"]
        for end in range(consecutive - 1, len(historical)):
            window = historical[end - consecutive + 1:end + 1]
            if all(item["equivalent_to_anchor"] for item in window):
                data["anchor_equivalence_onset_generation"] = window[0][
                    "opponent_generation"
                ]
                data["anchor_equivalence_confirmation_generation"] = window[-1][
                    "opponent_generation"
                ]
                break


def _write_csv(path, data):
    fields = [
        "anchor_generation", "opponent_generation", "anchor_wins", "opponent_wins",
        "draws", "total", "anchor_score_rate", "confidence_low", "confidence_high",
        "equivalent_to_anchor", "anchor_wins_as_first", "anchor_wins_as_second",
        "opponent_wins_as_first", "opponent_wins_as_second", "draws_anchor_first",
        "draws_anchor_second", "opponent_checkpoint_sha256",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=fields,
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(data["records"])
    atomic_write_text(path, buffer.getvalue())


def _configure_plot_font():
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


def _plot(path, data):
    if not data["records"]:
        return
    _configure_plot_font()
    records = data["records"]
    anchor = data["analysis_config"]["anchor_generation"]
    x = np.asarray([record["opponent_generation"] for record in records])
    score = np.asarray([record["anchor_score_rate"] for record in records])
    low = np.asarray([record["confidence_low"] for record in records])
    high = np.asarray([record["confidence_high"] for record in records])
    total = np.asarray([record["total"] for record in records], dtype=float)
    wins = np.asarray([record["anchor_wins"] for record in records]) / total
    losses = np.asarray([record["opponent_wins"] for record in records]) / total
    draws = np.asarray([record["draws"] for record in records]) / total

    fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
    status = "完了" if data["complete"] else "途中結果"
    fig.suptitle(
        f"固定アンカー評価：第{anchor}世代 対 学習履歴（{status}）",
        fontsize=17,
        fontweight="bold",
    )

    ax = axes[0]
    ax.axhspan(
        config.SATURATION_LOWER,
        config.SATURATION_UPPER,
        color="gray",
        alpha=0.16,
        label=f"同等性範囲 {config.SATURATION_LOWER:.0%}–{config.SATURATION_UPPER:.0%}",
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
        ax.axvline(onset, color="green", linestyle=":", linewidth=1.6,
                   label=f"固定アンカー同等性の起点：第{onset}世代")
    if confirmation is not None:
        ax.axvline(confirmation, color="darkgreen", linestyle="--", linewidth=1.4,
                   label=f"固定アンカー同等性の確認：第{confirmation}世代")
    ax.set_ylabel("アンカーの評価スコア率")
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")

    ax = axes[1]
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
    ax.set_ylabel(f"{data['analysis_config']['num_games']}局中の割合")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")

    fig.text(
        0.5,
        0.012,
        "全比較で同一の共通opening・色交換ペア・探索回数を使用。評価中断時は保存済み対戦から再開可能。",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0.02, 0.035, 0.99, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _validate_inputs(args):
    if args.step <= 0:
        raise ValueError("--step must be positive")
    if args.start_generation < 0:
        raise ValueError("--start-generation cannot be negative")
    if args.games <= 0 or args.games % 2:
        raise ValueError("--games must be a positive even number")
    if args.sims <= 0:
        raise ValueError("--sims must be positive")
    _normalized_analysis_tag(args.analysis_tag)


def _run(args):
    _validate_inputs(args)
    base_dir = Path(__file__).resolve().parent
    run_dir = (args.run_dir or (base_dir / "experiments" / config.experiment_name())).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory does not exist: {run_dir}")

    manifest_path = run_dir / "run_config.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest does not exist: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("protocol") != config.protocol_dict():
        raise ValueError(
            "Run protocol differs from the selected AZ_GAME/AZ_SIZE/AZ_SEED settings"
        )
    _validate_evaluation_identity(base_dir, manifest)

    checkpoints = _available_checkpoints(run_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint files found in {run_dir}")
    anchor = _resolve_anchor(args.anchor_generation, checkpoints)
    end = anchor if args.end_generation is None else min(args.end_generation, anchor)
    if end < args.start_generation:
        raise ValueError("--end-generation must not be smaller than --start-generation")
    targets = [
        generation for generation in sorted(checkpoints)
        if args.start_generation <= generation <= end
        and (generation - args.start_generation) % args.step == 0
    ]
    if anchor <= end and anchor not in targets:
        targets.append(anchor)
        targets.sort()
    if not targets:
        raise ValueError("No checkpoints match the requested generation range and step")

    anchor_path = checkpoints[anchor]
    anchor_hash = _sha256(anchor_path)
    analysis_config = _analysis_config(
        anchor,
        anchor_hash,
        targets,
        end,
        _sha256(manifest_path),
        _sha256(Path(__file__).resolve()),
        args,
    )
    output_dir = run_dir / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"latest_vs_history_anchor_{anchor:06d}"
    analysis_tag = _normalized_analysis_tag(args.analysis_tag)
    if analysis_tag is not None:
        stem = f"{stem}_{analysis_tag}"
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    plot_path = run_dir / f"{stem}.png"
    data = _load_or_initialize(json_path, analysis_config, args.force)

    game, wrapper_class = _game_and_network()
    anchor_net = wrapper_class(game)
    opponent_net = wrapper_class(game)
    anchor_net.load_checkpoint(
        str(run_dir), anchor_path.name, load_training_state=False, restore_rng=False
    )

    existing = {record["opponent_generation"]: record for record in data["records"]}
    for index, generation in enumerate(targets, start=1):
        opponent_path = checkpoints[generation]
        opponent_hash = _sha256(opponent_path)
        saved = existing.get(generation)
        if saved is not None:
            if saved.get("opponent_checkpoint_sha256") != opponent_hash:
                raise ValueError(
                    f"Checkpoint {generation} changed after its evaluation; use --force"
                )
            log.info("[%s/%s] Gen %s already evaluated; skipping", index, len(targets), generation)
            continue

        log.info(
            "[%s/%s] Anchor Gen %s vs Gen %s (%s games)",
            index, len(targets), anchor, generation, args.games,
        )
        opponent_net.load_checkpoint(
            str(run_dir), opponent_path.name, load_training_state=False, restore_rng=False
        )
        result = evaluate_pair(
            game,
            anchor_net,
            opponent_net,
            num_games=args.games,
            num_sims=args.sims,
            seed=config.SEED + 9_000_000,
        )
        low, high = _score_confidence_interval(
            result.pair_scores, z=config.CONFIDENCE_Z
        )
        record = {
            "anchor_generation": anchor,
            "opponent_generation": generation,
            "anchor_wins": result.model1_wins,
            "opponent_wins": result.model2_wins,
            "draws": result.draws,
            "total": result.total,
            "anchor_score_rate": result.score_rate,
            "confidence_low": low,
            "confidence_high": high,
            "equivalent_to_anchor": (
                low >= config.SATURATION_LOWER and high <= config.SATURATION_UPPER
            ),
            "anchor_wins_as_first": result.model1_wins_first,
            "anchor_wins_as_second": result.model1_wins_second,
            "opponent_wins_as_first": result.model2_wins_first,
            "opponent_wins_as_second": result.model2_wins_second,
            "draws_anchor_first": result.draws_first,
            "draws_anchor_second": result.draws_second,
            "pair_scores": list(result.pair_scores),
            "opponent_checkpoint_sha256": opponent_hash,
        }
        data["records"].append(record)
        existing[generation] = record
        _update_summary(data)
        atomic_json_dump(json_path, data)
        _write_csv(csv_path, data)
        _plot(plot_path, data)

    _update_summary(data)
    atomic_json_dump(json_path, data)
    _write_csv(csv_path, data)
    _plot(plot_path, data)
    log.info("Analysis JSON: %s", json_path)
    log.info("Analysis CSV:  %s", csv_path)
    log.info("Analysis plot: %s", plot_path)
    if data["complete"]:
        log.info(
            "Anchor-equivalence onset/confirmation on the selected grid: %s / %s",
            data["anchor_equivalence_onset_generation"],
            data["anchor_equivalence_confirmation_generation"],
        )


def main():
    args = _arguments()
    base_dir = Path(__file__).resolve().parent
    # Do not let post-hoc GPU evaluation contend with training; it would distort
    # both wall times and can exhaust VRAM.  The lock file itself is retained.
    with ExperimentLock(base_dir / "experiments" / ".fixed_protocol_training.lock"):
        _run(args)


if __name__ == "__main__":
    main()
