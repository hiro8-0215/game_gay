"""Extract paper statistics from local self-play archives without exporting positions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def othello_legal(boards):
    size = boards.shape[1]
    ours = np.pad(boards == 1, ((0, 0), (1, 1), (1, 1)))
    theirs = np.pad(boards == -1, ((0, 0), (1, 1), (1, 1)))
    moves = np.zeros_like(boards, dtype=bool)
    for dr, dc in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
        row = slice(1 + dr, 1 + dr + size)
        col = slice(1 + dc, 1 + dc + size)
        ray = ours[:, row, col] & theirs[:, 1:-1, 1:-1]
        padded = np.zeros_like(ours)
        for _ in range(size - 2):
            padded[:, 1:-1, 1:-1] = ray
            shifted = padded[:, row, col]
            moves |= shifted
            ray = shifted & theirs[:, 1:-1, 1:-1]
    return (moves & (boards == 0)).sum(axis=(1, 2))


def legal_counts(game, size, boards):
    if game == "othello":
        counts = othello_legal(boards)
        return np.maximum(counts, 1), counts == 0  # Forced pass is one legal action.
    if game == "hex":
        counts = (boards == 0).sum(axis=(1, 2))
    elif game == "connect4":
        counts = (boards[:, 0, :] == 0).sum(axis=1)
    elif game == "mancala":
        counts = (boards.reshape(len(boards), -1)[:, :size] > 0).sum(axis=1)
    else:
        raise ValueError(f"Unsupported game: {game}")
    return counts, np.zeros(len(boards), dtype=bool)


def summarize(path, protocol, metric):
    with np.load(path, allow_pickle=False) as data:
        used = int(data["used_count"].item())
        model_generation = int(data["model_generation"].item())
        games = int(data["games"].item())
        boards = np.ascontiguousarray(data["boards"][:used], dtype=np.int8)
        policies = data["policies"][:used].astype(np.float64)
    if (used <= 0 or len(boards) != used or len(policies) != used
            or model_generation != metric["iteration"] - 1
            or used != metric["used_positions"] or games != metric["selfplay_games"]):
        raise ValueError(f"Archive does not match committed metrics: {path}")
    counts, passes = legal_counts(protocol["game"], protocol["size"], boards)
    if np.any(counts < 1) or np.any((policies > 0).sum(axis=1) > counts):
        raise ValueError(f"Invalid action counts: {path}")
    mass = policies.sum(axis=1, keepdims=True)
    if not np.isfinite(policies).all() or (policies < 0).any() or (mass <= 0).any():
        raise ValueError(f"Invalid policy probabilities: {path}")
    policies /= mass
    logs = np.zeros_like(policies)
    np.log(policies, out=logs, where=policies > 0)
    entropy = -(policies * logs).sum(axis=1)
    packed = boards.reshape(used, -1)
    states = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    histogram = np.bincount(counts)
    return {
        "game": protocol["game"], "size": protocol["size"], "seed": protocol["seed"],
        "generation": metric["iteration"], "selfplay_model_generation": model_generation,
        "used_positions": used, "generated_positions": metric["generated_positions"],
        "selfplay_games": games, "forced_actions": int(histogram[1]),
        "forced_passes": int(passes.sum()), "unique_positions_within_generation": len(np.unique(states)),
        "policy_entropy_nats_sum": float(entropy.sum()),
        "legal_action_histogram": json.dumps(histogram.tolist(), separators=(",", ":")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for run in sorted(args.experiments_dir.iterdir()):
        if not run.name.endswith(("_seed42", "_seed43", "_seed44")):
            continue
        if "_fixed-v4_" not in run.name and "_native-mcts-v2_" not in run.name:
            continue
        protocol = json.loads((run / "run_config.json").read_text(encoding="utf-8-sig"))["protocol"]
        for line in (run / "metrics.jsonl").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            metric = json.loads(line)
            if metric.get("metrics_commit_state") != "committed":
                continue
            path = run / "selfplay_archives" / f"generation_{metric['iteration'] - 1:06d}.npz"
            if path.is_file():
                rows.append(summarize(path, protocol, metric))
            else:
                print(f"Missing {run.name}: {path.name}", flush=True)
        print(f"{run.name}: {sum(r['game'] == protocol['game'] and r['size'] == protocol['size'] and r['seed'] == protocol['seed'] for r in rows)} generations", flush=True)
    if not rows:
        parser.exit(1, "No self-play archives found\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
