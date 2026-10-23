"""Analyze exported experiment JSON/JSONL without PyTorch, models or C++.

This program only reads saved results. It neither trains nor plays games.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_metrics(run: Path) -> list[dict]:
    rows = []
    filename = run / "metrics.jsonl"
    if not filename.is_file():
        return rows
    for line in filename.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if isinstance(row.get("iteration"), int) and row.get("metrics_commit_state", "committed") == "committed":
            rows.append(row)
    return sorted(rows, key=lambda row: row["iteration"])


def discover(experiments: Path, game: str, size: int | None, seeds: list[int] | None):
    found = []
    for run in sorted(experiments.iterdir()):
        manifest = run / "run_config.json"
        if not manifest.is_file():
            continue
        protocol = json.loads(manifest.read_text(encoding="utf-8-sig"))["protocol"]
        if game != "all" and protocol["game"] != game:
            continue
        if size is not None and protocol["size"] != size:
            continue
        if seeds is not None and protocol["seed"] not in seeds:
            continue
        metrics = load_metrics(run)
        evaluations = []
        for filename in sorted((run / "evaluations").glob("latest_vs_history_anchor_*.json")):
            payload = json.loads(filename.read_text(encoding="utf-8-sig"))
            evaluations.append((filename, payload))
        found.append((run, protocol, metrics, evaluations))
    return found


def select_evaluations(evaluations, anchor: int | None, all_results: bool):
    candidates = [(p, d) for p, d in evaluations
                  if anchor is None or d["analysis_config"]["anchor_generation"] == anchor]
    if all_results or not candidates:
        return candidates
    complete = [(p, d) for p, d in candidates if d.get("complete")]
    # Prefer a completed, untagged full-history analysis. A recent-only or
    # supplemental analysis must not silently replace the primary result.
    primary = [(p, d) for p, d in complete
               if p.stem == f"latest_vs_history_anchor_{d['analysis_config']['anchor_generation']:06d}"]
    pool = primary or complete or candidates
    return [max(pool, key=lambda item: item[1]["analysis_config"]["anchor_generation"])]


def summarize(run: Path, protocol: dict, metrics: list[dict], filename=None, payload=None):
    analysis = payload.get("analysis_config", {}) if payload else {}
    onset = payload.get("anchor_equivalence_onset_generation") if payload else None
    at_onset = [m for m in metrics if onset is not None and m["iteration"] <= onset]
    return {
        "run": run.name, "game": protocol["game"], "size": protocol["size"],
        "seed": protocol["seed"], "protocol": protocol.get("protocol_version"),
        "implementation": protocol.get("implementation_version"),
        "latest_committed_generation": metrics[-1]["iteration"] if metrics else 0,
        "evaluation_file": filename.name if filename else None,
        "evaluation_complete": bool(payload.get("complete")) if payload else False,
        "anchor_generation": analysis.get("anchor_generation"),
        "history_step": analysis.get("step"), "games_per_comparison": analysis.get("num_games"),
        "mcts_simulations": analysis.get("num_mcts_sims"),
        "onset_generation": onset,
        "confirmation_generation": payload.get("anchor_equivalence_confirmation_generation") if payload else None,
        "comparisons_saved": len(payload.get("records", [])) if payload else 0,
        "used_positions_at_onset": sum(m.get("used_positions", 0) for m in at_onset) if onset is not None else None,
        "training_wall_hours_to_onset": sum(m.get("iteration_wall_seconds", 0) for m in at_onset) / 3600 if at_onset else None,
        "status": ("not_evaluated" if payload is None else "partial" if not payload.get("complete")
                   else "equivalence_detected" if onset is not None else "not_detected_at_this_anchor"),
    }


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    return plt, PercentFormatter


def plot_evaluation(payload: dict, title: str, target: Path):
    plt, percent = plotting()
    records = sorted(payload.get("records", []), key=lambda r: r["opponent_generation"])
    if not records:
        return
    cfg = payload["analysis_config"]
    x = [r["opponent_generation"] for r in records]
    score = [r["anchor_score_rate"] for r in records]
    low = [max(0, r["anchor_score_rate"] - r["confidence_low"]) for r in records]
    high = [max(0, r["confidence_high"] - r["anchor_score_rate"]) for r in records]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, layout="constrained")
    axes[0].errorbar(x, score, yerr=[low, high], marker="o", markersize=3, capsize=2,
                     label="Anchor score (95% CI)")
    axes[0].axhspan(*cfg.get("equivalence_bounds", [0.45, 0.55]), color="gray", alpha=0.15)
    axes[0].axhline(0.5, color="red", linestyle="--", linewidth=1)
    onset = payload.get("anchor_equivalence_onset_generation")
    confirmation = payload.get("anchor_equivalence_confirmation_generation")
    if onset is not None:
        axes[0].axvline(onset, color="green", linestyle=":", label=f"Onset {onset}")
    if confirmation is not None:
        axes[0].axvline(confirmation, color="green", linestyle="--", label=f"Confirmed {confirmation}")
    totals = [r["total"] for r in records]
    axes[1].stackplot(x,
        [r["anchor_wins"] / n for r, n in zip(records, totals)],
        [r["opponent_wins"] / n for r, n in zip(records, totals)],
        [r["draws"] / n for r, n in zip(records, totals)],
        labels=["Anchor wins", "History wins", "Draws"], alpha=0.7)
    if all("anchor_wins_as_first" in r for r in records):
        axes[2].plot(x, [(r["anchor_wins_as_first"] + r["opponent_wins_as_first"]) / n
                         for r, n in zip(records, totals)], label="First-player wins")
        axes[2].plot(x, [(r["anchor_wins_as_second"] + r["opponent_wins_as_second"]) / n
                         for r, n in zip(records, totals)], label="Second-player wins")
        axes[2].plot(x, [r["draws"] / n for r, n in zip(records, totals)], label="Draws")
    axes[0].set_ylabel("Score (draw = 0.5)")
    axes[1].set_ylabel("Outcome proportion")
    axes[2].set_ylabel("Outcome by player order")
    axes[2].set_xlabel("Opponent generation")
    for ax in axes:
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(percent(1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    status = "complete" if payload.get("complete") else "partial"
    fig.suptitle(f"{title}\nAnchor {cfg['anchor_generation']} | {cfg['num_games']} games/comparison | {status}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def plot_metrics(metrics: list[dict], title: str, target: Path):
    if not metrics:
        return
    plt, _ = plotting()
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    x = [r["iteration"] for r in metrics]
    for key in ("policy_loss", "value_loss"):
        axes[0].plot(x, [r.get(key, float("nan")) for r in metrics], label=key)
    axes[0].set_ylabel("Loss")
    for key in ("selfplay_seconds", "training_seconds", "iteration_wall_seconds"):
        axes[1].plot(x, [r.get(key, float("nan")) / 60 for r in metrics], label=key)
    axes[1].set_ylabel("Minutes")
    axes[1].set_xlabel("Committed generation")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=Path(__file__).resolve().parent / "experiments")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output/saved_analysis")
    parser.add_argument("--game", choices=["all", "othello", "mancala", "connect4", "hex"], default="all")
    parser.add_argument("--size", type=int)
    parser.add_argument("--seed", type=int, nargs="+")
    parser.add_argument("--anchor-generation", type=int)
    parser.add_argument("--all", action="store_true", help="Plot every saved anchor/tag, including incomplete results")
    parser.add_argument("--summary-only", action="store_true", help="Write JSON/CSV without plotting (standard library only)")
    args = parser.parse_args()
    if not args.experiments_dir.is_dir():
        parser.error(f"Experiments directory not found: {args.experiments_dir}")
    runs = discover(args.experiments_dir, args.game, args.size, args.seed)
    if not runs:
        parser.error("No runs match the selected conditions")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, combined = [], defaultdict(list)
    for run, protocol, metrics, evaluations in runs:
        selected = select_evaluations(evaluations, args.anchor_generation, args.all)
        if not selected:
            summary.append(summarize(run, protocol, metrics))
        title = f"{protocol['game']} size={protocol['size']} seed={protocol['seed']} ({protocol.get('protocol_version')})"
        if not args.summary_only:
            plot_metrics(metrics, title, args.output_dir / run.name / "training_metrics.png")
        for filename, payload in selected:
            summary.append(summarize(run, protocol, metrics, filename, payload))
            if args.summary_only:
                continue
            plot_evaluation(payload, title, args.output_dir / run.name / (filename.stem + ".png"))
            cfg = payload["analysis_config"]
            if payload.get("complete") and filename.stem == f"latest_vs_history_anchor_{cfg['anchor_generation']:06d}":
                key = (protocol["game"], protocol["size"], protocol.get("protocol_version"),
                       protocol.get("implementation_version"), cfg["anchor_generation"], cfg["step"],
                       cfg["num_games"], cfg["num_mcts_sims"], cfg.get("opening_random_moves"))
                combined[key].append((protocol["seed"], payload))
    report = {
        "definition": "Saved fixed-anchor equivalence, not proof of optimal play",
        "notes": ["Anchors and evaluation grids may differ; inspect the anchor_generation and history_step columns.",
                  "Missing results remain missing. Partial evaluations are never treated as saturated.",
                  "Training wall time excludes post-hoc evaluation time and is measured on the original PC."],
        "rows": summary,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    if not args.summary_only:
        plt, percent = plotting()
        for key, items in combined.items():
            if len(items) < 2:
                continue
            game, size, version, implementation, anchor, step, games, sims, opening = key
            fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
            for seed, payload in sorted(items):
                recs = sorted(payload["records"], key=lambda r: r["opponent_generation"])
                ax.plot([r["opponent_generation"] for r in recs], [r["anchor_score_rate"] for r in recs], label=f"seed {seed}")
            ax.axhspan(0.45, 0.55, color="gray", alpha=0.15)
            ax.axhline(0.5, color="red", linestyle="--", linewidth=1)
            ax.set(xlabel="Opponent generation", ylabel="Anchor score", ylim=(0, 1.02),
                   title=f"{game} size={size}, anchor={anchor}, {version}/{implementation}\n{games} games, MCTS {sims}; no pooling across anchors")
            ax.yaxis.set_major_formatter(percent(1))
            ax.legend()
            ax.grid(alpha=0.2)
            fig.savefig(args.output_dir / f"{game}_{size}_{version}_{implementation}_anchor{anchor}_step{step}_games{games}_sims{sims}_opening{opening}_seeds.png", dpi=150)
            plt.close(fig)
    print(f"Read {len(runs)} runs; wrote {len(summary)} summary rows to {args.output_dir}")


if __name__ == "__main__":
    main()
