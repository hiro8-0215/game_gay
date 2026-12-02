"""Copy the game study and a small, model-free result snapshot for publication.

The source tree and running experiments are read-only inputs. The destination
must not exist, which prevents accidentally replacing a working checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


CODE_DIRS = {"othello", "mancala", "connect4", "hex", "gobang", "tictactoe",
             "tictactoe_3d", "tafl", "santorini", "rts", "dotsandboxes", "docker"}
SOURCE_SUFFIXES = {".py", ".cpp", ".h", ".md", ".txt", ".json", ".sh", ".ipynb"}
RESULT_SUFFIXES = {".json", ".csv", ".png"}
EXCLUDE_PARTS = {"__pycache__", ".git", "build", "recovery_archive", "archives", "replay"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export(source: Path, destination: Path) -> dict:
    source = source.resolve()
    destination = destination.resolve()
    if not (source / "Coach.py").is_file():
        raise ValueError(f"Not a game-study source directory: {source}")
    destination.mkdir(parents=True, exist_ok=False)
    inventory = []

    def put(relative: Path, data: bytes, origin: str):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        inventory.append({"path": relative.as_posix(), "bytes": len(data),
                          "sha256": digest(data), "kind": origin})

    for item in sorted(source.iterdir()):
        if item.is_file() and (item.suffix in SOURCE_SUFFIXES or item.name == "LICENSE"):
            if item.name == "README.md":
                put(Path("docs/README_ORIGINAL.md"), item.read_bytes(), "source")
            else:
                put(Path(item.name), item.read_bytes(), "source")
        elif item.is_dir() and item.name in CODE_DIRS:
            for file in sorted(item.rglob("*")):
                if not file.is_file() or (
                    file.suffix not in SOURCE_SUFFIXES and file.name != "Dockerfile.pytorch"
                ):
                    continue
                relative = file.relative_to(source)
                if EXCLUDE_PARTS.intersection(relative.parts):
                    continue
                raw = file.read_bytes()
                if file.suffix == ".ipynb":
                    notebook = json.loads(raw)
                    for cell in notebook["cells"]:
                        if cell["cell_type"] == "code":
                            cell["outputs"] = []
                            cell["execution_count"] = None
                        cell.get("metadata", {}).pop("outputId", None)
                    raw = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
                put(relative, raw, "source")

    for name in ("launch.json", "tasks.json"):
        data = json.loads((source / ".vscode" / name).read_text(encoding="utf-8-sig"))
        if name == "launch.json":
            for entry in data["configurations"]:
                entry.pop("python", None)
            data["configurations"].insert(0, {
                "name": "解析: 保存JSONから全グラフ・集計（GPU不要）",
                "type": "debugpy", "request": "launch",
                "program": "${workspaceFolder}/analyze_saved_results.py",
                "cwd": "${workspaceFolder}", "console": "integratedTerminal",
                "args": ["--all"],
            })
            data["configurations"].insert(1, {
                "name": "解析: ゲーム・seed指定（保存JSONのみ）",
                "type": "debugpy", "request": "launch",
                "program": "${workspaceFolder}/analyze_saved_results.py",
                "cwd": "${workspaceFolder}", "console": "integratedTerminal",
                "args": ["--game", "${input:savedGame}", "--seed", "${input:seed}"],
            })
            data["inputs"].append({"id": "savedGame", "type": "pickString",
                                   "description": "保存結果を表示するゲーム",
                                   "options": ["othello", "mancala", "connect4", "hex"],
                                   "default": "othello"})
        else:
            for entry in data["tasks"]:
                if "python" in str(entry.get("command", "")).lower():
                    entry["command"] = "${command:python.interpreterPath}"
        put(Path(".vscode") / name,
            (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            "portable_editor_settings")

    experiments = source / "experiments"
    for run in sorted(experiments.iterdir()):
        if run.is_file() and run.suffix in RESULT_SUFFIXES:
            if run.suffix == ".json":
                json.loads(run.read_text(encoding="utf-8-sig"))
            put(Path("experiments") / run.name, run.read_bytes(), "saved_result")
            continue
        if not run.is_dir() or run.name == "batch_runs":
            continue
        is_run = (run / "run_config.json").is_file()
        for file in sorted(run.rglob("*")):
            if not file.is_file():
                continue
            relative = file.relative_to(experiments)
            if EXCLUDE_PARTS.intersection(relative.parts):
                continue
            if not (file.suffix in RESULT_SUFFIXES or file.name == "metrics.jsonl"):
                continue
            # Within runs only metadata, committed metrics and result folders
            # are exported, not arbitrary JSON used by training persistence.
            within = file.relative_to(run)
            if is_run and len(within.parts) == 1 and file.suffix == ".json":
                if file.name not in {"run_config.json", "saturation.json", "execution_limits.json"}:
                    continue
            if is_run and len(within.parts) > 1 and within.parts[0] not in {"evaluations", "metrics"}:
                continue
            raw = file.read_bytes()
            if file.suffix == ".json":
                json.loads(raw.decode("utf-8-sig"))
            if file.name == "metrics.jsonl":
                kept = []
                for line in raw.decode("utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        # A running process may have a partially written tail.
                        break
                    if row.get("metrics_commit_state", "committed") == "committed":
                        kept.append(line)
                raw = ("\n".join(kept) + ("\n" if kept else "")).encode("utf-8")
            put(Path("experiments") / relative, raw, "saved_result")

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Code and saved result analysis on another PC, without training artifacts",
        "excluded": ["checkpoints/model weights", "self-play/replay archives", "native binaries",
                     "batch/temperature logs", "chat history", "unrelated projects"],
        "notes": ["Saved experiment manifests retain original source hashes and historical environment metadata.",
                  "metrics.jsonl contains only complete committed records available at export time.",
                  "The snapshot is not a training restart and does not include model weights."],
        "files": inventory,
    }
    (destination / "snapshot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"files": len(inventory), "MiB": round(sum(f["bytes"] for f in inventory) / 2**20, 2),
            "destination": str(destination)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.destination), ensure_ascii=False))
