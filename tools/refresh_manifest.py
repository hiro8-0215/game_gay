"""Refresh or verify the published snapshot inventory (not training manifests)."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", ".venv", "venv", "__pycache__", "output", "tmp", "build", ".pytest_cache"}
SUFFIXES = {".py", ".cpp", ".h", ".md", ".txt", ".json", ".jsonl", ".csv", ".png",
            ".sh", ".ipynb", ".tex", ".pdf", ".pptx"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest_path = ROOT / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.check:
        for record in manifest["files"]:
            raw = (ROOT / record["path"]).read_bytes()
            if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise SystemExit(f"Snapshot checksum mismatch: {record['path']}")
        print(f"Verified {len(manifest['files'])} snapshot files")
        return
    previous = {item["path"]: item for item in manifest["files"]}
    records = []
    for filename in sorted(ROOT.rglob("*")):
        relative = filename.relative_to(ROOT)
        if EXCLUDED.intersection(relative.parts) or not filename.is_file() or filename == manifest_path:
            continue
        if filename.suffix not in SUFFIXES and filename.name not in {
            ".gitignore", ".gitattributes", "LICENSE", "Dockerfile.pytorch"
        }:
            continue
        raw = filename.read_bytes()
        name = relative.as_posix()
        records.append({"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                        "kind": previous.get(name, {}).get("kind", "published_code_or_documentation")})
    manifest["files"] = records
    manifest["prepared_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Indexed {len(records)} files ({sum(r['bytes'] for r in records)/2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
