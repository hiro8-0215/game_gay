"""Compare the latest saved models from two independent training seeds.

The comparison uses one common opening set, colour-swapped pairs and the
registered MCTS budget.  Results are checkpoint-hash bound and are saved after
each chunk, so an interrupted evaluation can resume without replaying completed
chunks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiment_utils import ExperimentLock, atomic_json_dump, atomic_write_text


REGISTERED_SEEDS = (42, 43, 44)
CONDITIONS = {
    "othello-4": ("othello", 4, "Othello 4x4"),
    "othello-6": ("othello", 6, "Othello 6x6"),
    "othello-8": ("othello", 8, "Othello 8x8"),
    "mancala-4": ("mancala", 4, "Kalah(4,4)"),
    "mancala-6": ("mancala", 6, "Kalah(6,4)"),
    "connect4": ("connect4", 7, "Connect Four 7x6"),
    "hex-4": ("hex", 4, "Hex 4x4"),
    "hex-6": ("hex", 6, "Hex 6x6"),
    "hex-8": ("hex", 8, "Hex 8x8"),
}
ROLE_COUNT_FIELDS = (
    "model1_wins_first",
    "model2_wins_second",
    "draws_first",
    "model1_wins_second",
    "model2_wins_first",
    "draws_second",
)


@dataclass(frozen=True)
class Runtime:
    config: object
    game: object
    wrapper_class: type
    evaluate_pair: object
    native_module: object
    critical_sources: tuple[str, ...]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the latest saved checkpoints from two seeds."
    )
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--seed-a", type=int, choices=REGISTERED_SEEDS, required=True)
    parser.add_argument("--seed-b", type=int, choices=REGISTERED_SEEDS, required=True)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument(
        "--opening-seed",
        type=int,
        default=9_500_000,
        help="Common evaluation opening seed, independent of both training seeds.",
    )
    parser.add_argument(
        "--chunk-games",
        type=int,
        default=100,
        help="Even number of games committed after each resumable chunk.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate both runs and print the selected latest checkpoints only.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _validate_arguments(args: argparse.Namespace) -> None:
    if args.seed_a == args.seed_b:
        raise ValueError("--seed-a and --seed-b must be different")
    if args.games <= 0 or args.games % 2:
        raise ValueError("--games must be a positive even number")
    if args.sims <= 0:
        raise ValueError("--sims must be positive")
    if args.opening_seed < 0:
        raise ValueError("--opening-seed cannot be negative")
    if args.chunk_games <= 0 or args.chunk_games % 2:
        raise ValueError("--chunk-games must be a positive even number")


def _configure_environment(game_name: str, size: int, seed: int) -> None:
    # Set every selector explicitly so a stale VS Code terminal environment
    # cannot select another run.  Only one condition is loaded per process.
    if game_name in {"othello", "mancala"}:
        os.environ["AZ_GAME"] = game_name
        os.environ["AZ_SIZE"] = str(size)
        os.environ["AZ_SEED"] = str(seed)
        os.environ["AZ_NUM_ITERS"] = "5"
        os.environ["AZ_ONLINE_EVAL"] = "off"
        os.environ["AZ_4X4_EVERY_GEN_CHECKPOINTS"] = "on"
    else:
        os.environ["CG_GAME"] = game_name
        os.environ["CG_SIZE"] = str(size)
        os.environ["CG_SEED"] = str(seed)
        os.environ["CG_NUM_ITERS"] = "5"
        os.environ["CG_ONLINE_EVAL"] = "off"
        os.environ["CG_4X4_EVERY_GEN_CHECKPOINTS"] = "on"


def _runtime(game_name: str, size: int) -> Runtime:
    if game_name == "othello":
        import config
        import fast_mcts
        from evaluation import evaluate_pair
        from othello.OthelloGame import OthelloGame
        from othello.pytorch.NNet import NNetWrapper

        return Runtime(
            config,
            OthelloGame(size),
            NNetWrapper,
            evaluate_pair,
            fast_mcts,
            (
                "config.py",
                "evaluation.py",
                "othello_mcts.cpp",
                "othello/OthelloGame.py",
                "othello/OthelloLogic.py",
                "othello/pytorch/OthelloNNet.py",
                "othello/pytorch/NNet.py",
            ),
        )
    if game_name == "mancala":
        from mancala_protocol import apply

        apply()
        import config
        import fast_mancala
        from mancala.MancalaGame import MancalaGame
        from mancala.pytorch.NNet import NNetWrapper
        from mancala_native import evaluate_pair

        return Runtime(
            config,
            MancalaGame(size),
            NNetWrapper,
            evaluate_pair,
            fast_mancala,
            (
                "config.py",
                "evaluation.py",
                "mancala_protocol.py",
                "mancala_native.py",
                "mancala_mcts.cpp",
                "mancala/MancalaGame.py",
                "mancala/MancalaLogic.py",
                "mancala/pytorch/MancalaNNet.py",
                "mancala/pytorch/NNet.py",
            ),
        )

    import crossgame_config as config
    import fast_placement
    from crossgame_evaluation import evaluate_pair
    from crossgame_nnet import NNetWrapper

    if game_name == "connect4":
        from connect4.FixedConnect4Game import FixedConnect4Game

        game = FixedConnect4Game()
        game_sources = ("connect4/FixedConnect4Game.py",)
    else:
        from hex.HexGame import HexGame

        game = HexGame(size)
        game_sources = ("hex/HexGame.py",)
    return Runtime(
        config,
        game,
        NNetWrapper,
        evaluate_pair,
        fast_placement,
        (
            "config.py",
            "crossgame_config.py",
            "crossgame_evaluation.py",
            "crossgame_nnet.py",
            "placement_mcts.cpp",
            *game_sources,
        ),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(run_dir: Path) -> tuple[Path, dict]:
    path = run_dir / "run_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run manifest does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return path, json.load(handle)


def _latest_checkpoint(run_dir: Path) -> tuple[int, Path]:
    checkpoints: dict[int, Path] = {}
    for path in run_dir.glob("checkpoint_*.pth.tar"):
        match = re.fullmatch(r"checkpoint_(\d+)\.pth\.tar", path.name)
        if match:
            checkpoints[int(match.group(1))] = path
    if not checkpoints:
        raise FileNotFoundError(f"No numbered checkpoint exists: {run_dir}")
    generation = max(checkpoints)
    return generation, checkpoints[generation]


def _protocol_without_seed(protocol: dict) -> dict:
    normalized = dict(protocol)
    normalized.pop("seed", None)
    return normalized


def _validate_identity(
    base_dir: Path,
    runtime: Runtime,
    manifest_a: dict,
    manifest_b: dict,
    seed_a: int,
    seed_b: int,
) -> None:
    expected_a = runtime.config.protocol_dict(seed=seed_a)
    expected_b = runtime.config.protocol_dict(seed=seed_b)
    protocol_a = manifest_a.get("protocol") or {}
    protocol_b = manifest_b.get("protocol") or {}
    if protocol_a != expected_a:
        raise ValueError(f"seed{seed_a} run protocol differs from the selected condition")
    if protocol_b != expected_b:
        raise ValueError(f"seed{seed_b} run protocol differs from the selected condition")
    if _protocol_without_seed(protocol_a) != _protocol_without_seed(protocol_b):
        raise ValueError("The two training protocols differ by more than the seed")

    hashes_a = manifest_a.get("source_hashes") or {}
    hashes_b = manifest_b.get("source_hashes") or {}
    mismatches: list[str] = []
    for relative in runtime.critical_sources:
        current_path = base_dir / relative
        current = _sha256(current_path) if current_path.is_file() else None
        if not current or hashes_a.get(relative) != current or hashes_b.get(relative) != current:
            mismatches.append(relative)

    native_path = Path(runtime.native_module.__file__).resolve()
    native_hash = _sha256(native_path)
    embedded = getattr(runtime.native_module, "source_sha256", None)
    for label, manifest in ((f"seed{seed_a}", manifest_a), (f"seed{seed_b}", manifest_b)):
        native = manifest.get("native_module") or {}
        if (
            native.get("name") != native_path.name
            or native.get("sha256") != native_hash
            or native.get("embedded_source_sha256") != embedded
        ):
            mismatches.append(f"{native_path.name} ({label})")
    if mismatches:
        raise ValueError(
            "Evaluation-critical implementation differs between saved runs/current code: "
            + ", ".join(sorted(set(mismatches)))
        )


def _load_model(runtime: Runtime, run_dir: Path, checkpoint: Path, manifest: dict, generation: int):
    wrapper = runtime.wrapper_class(runtime.game)
    payload = wrapper.load_checkpoint(
        str(run_dir),
        checkpoint.name,
        load_training_state=False,
        restore_rng=False,
        validate_protocol=False,
    )
    if payload.get("protocol") and payload["protocol"] != manifest.get("protocol"):
        raise ValueError(f"Checkpoint protocol differs from its run manifest: {checkpoint}")
    saved_generation = payload.get("iteration")
    if saved_generation is not None and int(saved_generation) != generation:
        raise ValueError(
            f"Checkpoint generation metadata mismatch: filename Gen {generation}, "
            f"payload Gen {saved_generation}"
        )
    return wrapper


def _score_interval(pair_scores: list[float], z: float) -> tuple[float, float]:
    count = len(pair_scores)
    if count <= 1:
        return 0.0, 1.0
    mean = sum(pair_scores) / count
    variance = sum((score - mean) ** 2 for score in pair_scores) / (count - 1)
    margin = z * math.sqrt(variance) / math.sqrt(count)
    return max(0.0, mean - margin), min(1.0, mean + margin)


def _aggregate(data: dict) -> dict:
    counts = {field: 0 for field in ROLE_COUNT_FIELDS}
    pair_scores: list[float] = []
    for chunk in data["chunks"]:
        result = chunk["result"]
        for field in ROLE_COUNT_FIELDS:
            counts[field] += int(result[field])
        pair_scores.extend(map(float, result["pair_scores"]))

    model1_wins = counts["model1_wins_first"] + counts["model1_wins_second"]
    model2_wins = counts["model2_wins_first"] + counts["model2_wins_second"]
    draws = counts["draws_first"] + counts["draws_second"]
    total = model1_wins + model2_wins + draws
    score_rate = (model1_wins + 0.5 * draws) / total if total else 0.5
    low, high = _score_interval(
        pair_scores, float(data["analysis_config"]["confidence_z"])
    )
    half = total // 2
    first_score = (
        counts["model1_wins_first"] + 0.5 * counts["draws_first"]
    ) / half if half else 0.5
    second_score = (
        counts["model1_wins_second"] + 0.5 * counts["draws_second"]
    ) / half if half else 0.5
    if low > 0.5:
        conclusion = "seed_a_stronger"
    elif high < 0.5:
        conclusion = "seed_b_stronger"
    else:
        conclusion = "no_significant_difference"
    return {
        **counts,
        "seed_a_wins": model1_wins,
        "seed_b_wins": model2_wins,
        "draws": draws,
        "total": total,
        "seed_a_score_rate": score_rate,
        "confidence_low": low,
        "confidence_high": high,
        "seed_a_score_as_first": first_score,
        "seed_a_score_as_second": second_score,
        "pair_scores": pair_scores,
        "conclusion": conclusion,
        "practically_equivalent_45_55": low >= 0.45 and high <= 0.55,
    }


def _write_csv(path: Path, data: dict) -> None:
    config = data["analysis_config"]
    result = data["aggregate"]
    row = {
        "condition": config["condition"],
        "seed_a": config["seed_a"],
        "generation_a": config["generation_a"],
        "seed_b": config["seed_b"],
        "generation_b": config["generation_b"],
        "games": config["num_games"],
        "sims": config["num_mcts_sims"],
        "opening_seed": config["opening_seed"],
        "seed_a_wins": result["seed_a_wins"],
        "seed_b_wins": result["seed_b_wins"],
        "draws": result["draws"],
        "seed_a_score_rate": result["seed_a_score_rate"],
        "confidence_low": result["confidence_low"],
        "confidence_high": result["confidence_high"],
        "seed_a_score_as_first": result["seed_a_score_as_first"],
        "seed_a_score_as_second": result["seed_a_score_as_second"],
        "conclusion": result["conclusion"],
        "complete": data["complete"],
    }
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    atomic_write_text(path, buffer.getvalue())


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


def _plot(path: Path, data: dict) -> None:
    result = data["aggregate"]
    if not result["total"]:
        return
    config = data["analysis_config"]
    _configure_plot_font()
    seed_a = config["seed_a"]
    seed_b = config["seed_b"]
    total = result["total"]
    proportions = [
        result["seed_a_wins"] / total,
        result["draws"] / total,
        result["seed_b_wins"] / total,
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    status = "完了" if data["complete"] else "途中結果"
    fig.suptitle(
        f"seed間・最新モデル対戦：{config['condition_label']}（{status}）\n"
        f"seed{seed_a} 第{config['generation_a']}世代 vs "
        f"seed{seed_b} 第{config['generation_b']}世代",
        fontsize=16,
        fontweight="bold",
    )

    ax = axes[0]
    left = 0.0
    colors = ("#4e79a7", "#bab0ac", "#e15759")
    labels = (f"seed{seed_a}勝利", "引き分け", f"seed{seed_b}勝利")
    for value, color, label in zip(proportions, colors, labels):
        ax.barh([0], [value], left=left, color=color, label=f"{label} {value:.1%}")
        if value >= 0.06:
            ax.text(left + value / 2, 0, f"{value:.1%}", ha="center", va="center")
        left += value
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_yticks([])
    ax.set_title(f"{result['total']}局の勝敗内訳")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)

    ax = axes[1]
    scores = [
        result["seed_a_score_rate"],
        result["seed_a_score_as_first"],
        result["seed_a_score_as_second"],
    ]
    bars = ax.bar(
        ["総合", "先手時", "後手時"],
        scores,
        color=["#1769aa", "#59a14f", "#f28e2b"],
        alpha=0.9,
    )
    ax.errorbar(
        [0],
        [result["seed_a_score_rate"]],
        yerr=[[
            result["seed_a_score_rate"] - result["confidence_low"]
        ], [
            result["confidence_high"] - result["seed_a_score_rate"]
        ]],
        color="black",
        capsize=5,
        linewidth=1.4,
    )
    ax.axhspan(0.45, 0.55, color="gray", alpha=0.14, label="実用的同等範囲 45%–55%")
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="50%")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.025, f"{score:.1%}", ha="center")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel(f"seed{seed_a}の評価スコア率")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="best")

    fig.text(
        0.5,
        0.012,
        "共通opening・色交換ペア・同一MCTS回数を使用。誤差線はopeningペアを単位とする95%信頼区間。",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0.03, 0.04, 0.98, 0.92))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _save(json_path: Path, csv_path: Path, plot_path: Path, data: dict) -> None:
    data["aggregate"] = _aggregate(data)
    data["complete"] = data["aggregate"]["total"] == data["analysis_config"]["num_games"]
    atomic_json_dump(json_path, data)
    _write_csv(csv_path, data)
    _plot(plot_path, data)


def _run(args: argparse.Namespace) -> None:
    _validate_arguments(args)
    base_dir = Path(__file__).resolve().parent
    experiments_dir = base_dir / "experiments"
    game_name, size, condition_label = CONDITIONS[args.condition]
    _configure_environment(game_name, size, args.seed_a)
    runtime = _runtime(game_name, size)

    run_a = experiments_dir / runtime.config.experiment_name(seed=args.seed_a)
    run_b = experiments_dir / runtime.config.experiment_name(seed=args.seed_b)
    if not run_a.is_dir():
        raise FileNotFoundError(f"seed{args.seed_a} experiment does not exist: {run_a}")
    if not run_b.is_dir():
        raise FileNotFoundError(f"seed{args.seed_b} experiment does not exist: {run_b}")
    manifest_path_a, manifest_a = _manifest(run_a)
    manifest_path_b, manifest_b = _manifest(run_b)
    _validate_identity(
        base_dir, runtime, manifest_a, manifest_b, args.seed_a, args.seed_b
    )
    generation_a, checkpoint_a = _latest_checkpoint(run_a)
    generation_b, checkpoint_b = _latest_checkpoint(run_b)
    hash_a = _sha256(checkpoint_a)
    hash_b = _sha256(checkpoint_b)

    print(
        f"{condition_label}: seed{args.seed_a} Gen {generation_a} vs "
        f"seed{args.seed_b} Gen {generation_b}",
        flush=True,
    )
    if args.dry_run:
        print(
            f"[DRY RUN] Validated both manifests, evaluator identity and latest "
            f"checkpoints; no games were played.",
            flush=True,
        )
        return

    analysis_config = {
        "analysis_version": "cross-seed-finals-v1",
        "condition": args.condition,
        "condition_label": condition_label,
        "game": game_name,
        "size": size,
        "seed_a": args.seed_a,
        "generation_a": generation_a,
        "checkpoint_a": checkpoint_a.name,
        "checkpoint_a_sha256": hash_a,
        "run_manifest_a_sha256": _sha256(manifest_path_a),
        "seed_b": args.seed_b,
        "generation_b": generation_b,
        "checkpoint_b": checkpoint_b.name,
        "checkpoint_b_sha256": hash_b,
        "run_manifest_b_sha256": _sha256(manifest_path_b),
        "num_games": args.games,
        "num_mcts_sims": args.sims,
        "opening_random_moves": int(runtime.config.EVAL_OPENING_RANDOM_MOVES),
        "opening_seed": args.opening_seed,
        "colour_swapped_pairs": True,
        "score_rule": "win=1, draw=0.5, loss=0",
        "confidence_z": float(runtime.config.CONFIDENCE_Z),
        "confidence_unit": "paired_opening_cluster",
        "chunk_games": args.chunk_games,
    }
    output_dir = experiments_dir / "cross_seed_evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{args.condition}_seed{args.seed_a}_g{generation_a:06d}_vs_"
        f"seed{args.seed_b}_g{generation_b:06d}_{args.games}games_"
        f"{args.sims}sims_open{args.opening_seed}"
    )
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    plot_path = output_dir / f"{stem}.png"
    if json_path.exists() and not args.force:
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("analysis_config") != analysis_config:
            raise ValueError(
                f"Saved result settings differ: {json_path}. Use --force to replace it."
            )
    else:
        data = {
            "protocol_a": manifest_a["protocol"],
            "protocol_b": manifest_b["protocol"],
            "analysis_config": analysis_config,
            "chunks": [],
            "aggregate": {},
            "complete": False,
        }

    completed_games = sum(int(chunk["games"]) for chunk in data["chunks"])
    if completed_games > args.games:
        raise ValueError("Saved chunks exceed the requested number of games")
    if completed_games == args.games:
        _save(json_path, csv_path, plot_path, data)
        print(f"Evaluation already complete: {json_path}", flush=True)
        return

    print(
        f"Formal evaluation: {args.games} games, MCTS {args.sims}, "
        f"common opening seed {args.opening_seed}, colour-swapped pairs",
        flush=True,
    )
    model_a = _load_model(runtime, run_a, checkpoint_a, manifest_a, generation_a)
    model_b = _load_model(runtime, run_b, checkpoint_b, manifest_b, generation_b)

    while completed_games < args.games:
        chunk_games = min(args.chunk_games, args.games - completed_games)
        if chunk_games % 2:
            raise ValueError("The final evaluation chunk must contain an even game count")
        completed_pairs = completed_games // 2
        chunk_seed = args.opening_seed + completed_pairs
        chunk_index = len(data["chunks"]) + 1
        total_chunks = math.ceil(args.games / args.chunk_games)
        print(
            f"[{chunk_index}/{total_chunks}] games {completed_games + 1}-"
            f"{completed_games + chunk_games} (opening seed {chunk_seed})",
            flush=True,
        )
        result = runtime.evaluate_pair(
            runtime.game,
            model_a,
            model_b,
            num_games=chunk_games,
            num_sims=args.sims,
            seed=chunk_seed,
            opening_random_moves=runtime.config.EVAL_OPENING_RANDOM_MOVES,
        )
        data["chunks"].append({
            "index": chunk_index,
            "games": chunk_games,
            "first_global_pair_index": completed_pairs,
            "opening_seed": chunk_seed,
            "result": result.as_dict(),
        })
        completed_games += chunk_games
        _save(json_path, csv_path, plot_path, data)
        aggregate = data["aggregate"]
        print(
            f"  cumulative score seed{args.seed_a}: "
            f"{aggregate['seed_a_score_rate']:.3f} "
            f"[{aggregate['confidence_low']:.3f}, "
            f"{aggregate['confidence_high']:.3f}]",
            flush=True,
        )

    aggregate = data["aggregate"]
    print(
        f"Complete: seed{args.seed_a} wins {aggregate['seed_a_wins']}, "
        f"seed{args.seed_b} wins {aggregate['seed_b_wins']}, "
        f"draws {aggregate['draws']}",
        flush=True,
    )
    print(
        f"seed{args.seed_a} score {aggregate['seed_a_score_rate']:.3%}; "
        f"95% CI [{aggregate['confidence_low']:.3%}, "
        f"{aggregate['confidence_high']:.3%}]; "
        f"conclusion={aggregate['conclusion']}",
        flush=True,
    )
    print(f"JSON: {json_path}", flush=True)
    print(f"CSV:  {csv_path}", flush=True)
    print(f"Plot: {plot_path}", flush=True)


def main() -> None:
    args = _arguments()
    base_dir = Path(__file__).resolve().parent
    if args.dry_run:
        _run(args)
        return
    with ExperimentLock(base_dir / "experiments" / ".fixed_protocol_training.lock"):
        _run(args)


if __name__ == "__main__":
    main()
