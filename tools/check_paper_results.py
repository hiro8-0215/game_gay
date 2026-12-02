"""Check saved evaluation arithmetic and aggregate published position statistics."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_evaluation(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = data["analysis_config"]
    low_bound, high_bound = cfg["equivalence_bounds"]
    consecutive = cfg["equivalence_consecutive"]
    anchor = cfg["anchor_generation"]
    records = sorted(data["records"], key=lambda record: record["opponent_generation"])
    generations = [r["opponent_generation"] for r in records]
    if len(set(generations)) != len(generations):
        raise ValueError(f"Duplicate evaluated generation: {path}")
    complete = set(generations) == set(cfg["target_generations"])
    onset = confirmation = None
    window = []
    for record in records:
        generation = record["opponent_generation"]
        scores = record["pair_scores"]
        wins, losses, draws = (record[k] for k in ("anchor_wins", "opponent_wins", "draws"))
        total = record["total"]
        if total != wins + losses + draws or 2 * len(scores) != total or not scores:
            raise ValueError(f"Game count mismatch: {path}, generation {generation}")
        score = statistics.mean(scores)
        margin = cfg["confidence_z"] * statistics.stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else None
        low, high = (max(0, score - margin), min(1, score + margin)) if margin is not None else (0, 1)
        expected = (score, low, high)
        actual = tuple(record[key] for key in ("anchor_score_rate", "confidence_low", "confidence_high"))
        if not math.isclose(score, (wins + 0.5 * draws) / total, abs_tol=1e-10) or any(
            not math.isclose(a, b, abs_tol=1e-10) for a, b in zip(expected, actual)
        ):
            raise ValueError(f"Score or interval mismatch: {path}, generation {generation}")
        qualifies = low_bound <= low and high <= high_bound
        if qualifies != record["equivalent_to_anchor"]:
            raise ValueError(f"Equivalence mismatch: {path}, generation {generation}")
        if generation != anchor:
            if qualifies:
                window.append(generation)
                if complete and onset is None and len(window) == consecutive:
                    onset, confirmation = window[0], window[-1]
            else:
                window.clear()
    actual = (data["complete"], data["anchor_equivalence_onset_generation"],
              data["anchor_equivalence_confirmation_generation"])
    if (complete, onset, confirmation) != actual:
        raise ValueError(f"Saturation summary mismatch: {path}")
    return {"run": path.parents[1].name, "file": path.name, "anchor": anchor,
            "step": cfg["step"], "comparisons": len(records), "complete": complete,
            "onset": onset, "confirmation": confirmation}


def summarize_selfplay(path, expected_counts):
    groups = {}
    seen = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["game"], int(row["size"]), int(row["seed"]))
            group = groups.setdefault(key, {"generations": set(), "hist": Counter(), "positions": 0,
                                            "duplicates": 0, "entropy": 0.0, "passes": 0})
            generation = int(row["generation"])
            if generation in group["generations"]:
                raise ValueError(f"Duplicate generation: {key}, {generation}")
            histogram = json.loads(row["legal_action_histogram"])
            used = int(row["used_positions"])
            unique = int(row["unique_positions_within_generation"])
            if used <= 0 or sum(histogram) != used or histogram[0] != 0 or not 1 <= unique <= used:
                raise ValueError(f"Inconsistent position statistics: {key}, {generation}")
            identity = (*key, generation)
            counts = (used, int(row["generated_positions"]), int(row["selfplay_games"]))
            if counts != expected_counts.get(identity):
                raise ValueError(f"Counts differ from saved training metrics: {identity}")
            seen.add(identity)
            group["generations"].add(generation)
            group["hist"].update(dict(enumerate(histogram)))
            group["positions"] += used
            group["duplicates"] += used - unique
            group["entropy"] += float(row["policy_entropy_nats_sum"])
            group["passes"] += int(row["forced_passes"])
    if seen != expected_counts.keys():
        raise ValueError(f"Missing {len(expected_counts.keys() - seen)} committed generations")
    results = []
    for (game, size, seed), group in sorted(groups.items()):
        n = group["positions"]
        hist = group["hist"]
        results.append({"game": game, "size": size, "seed": seed,
                        "generations_analyzed": len(group["generations"]),
                        "first_generation": min(group["generations"]),
                        "last_generation": max(group["generations"]), "used_positions": n,
                        "mean_legal_actions": sum(k * v for k, v in hist.items()) / n,
                        "forced_action_rate": hist[1] / n, "forced_pass_rate": group["passes"] / n,
                        "mean_policy_entropy_nats": group["entropy"] / n,
                        "within_generation_duplicate_rate": group["duplicates"] / n,
                        "legal_action_histogram": json.dumps([hist[k] for k in range(max(hist) + 1)],
                                                             separators=(",", ":"))})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/paper_checks")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    expected_counts = {}
    for run in sorted((ROOT / "experiments").iterdir()):
        if not run.name.endswith(("_seed42", "_seed43", "_seed44")):
            continue
        if "_fixed-v4_" not in run.name and "_native-mcts-v2_" not in run.name:
            continue
        protocol = json.loads((run / "run_config.json").read_text(encoding="utf-8-sig"))["protocol"]
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                metric = json.loads(line)
                if metric["metrics_commit_state"] == "committed":
                    key = (protocol["game"], protocol["size"], protocol["seed"], metric["iteration"])
                    expected_counts[key] = (metric["used_positions"], metric["generated_positions"],
                                            metric["selfplay_games"])
        checks.extend(check_evaluation(path) for path in sorted(
            (run / "evaluations").glob("latest_vs_history_anchor_*.json")))
    stats = summarize_selfplay(ROOT / "analysis_data/selfplay_by_generation.csv", expected_counts)
    if len(stats) != 27 or len({r["run"] for r in checks if r["onset"] is not None}) != 27:
        raise ValueError("Expected 27 current experiment conditions with results")
    for name, rows in (("selfplay_summary.csv", stats), ("evaluation_audit.csv", checks)):
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(f"Checked {len(checks)} stored evaluations and {len(expected_counts)} generations across {len(stats)} runs.")


if __name__ == "__main__":
    main()
