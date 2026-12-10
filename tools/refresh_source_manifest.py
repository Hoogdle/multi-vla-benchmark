#!/usr/bin/env python3
"""Refresh source checksums after an intentional source-only change."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".runtime", ".support", "__pycache__", ".pytest_cache", "datasets", "checkpoints", "artifact_parts", "build", "dist", ".venv"}


def main():
    path = ROOT / "release_manifest.json"
    manifest = json.loads(path.read_text())
    old = {row["path"]: row for row in manifest["files"]}
    files = []
    paths = []
    for directory, dirs, names in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.endswith(".egg-info"))
        paths.extend(Path(directory) / name for name in names)
    for p in sorted(paths):
        relative = p.relative_to(ROOT)
        if any(part in SKIP or part.endswith(".egg-info") for part in relative.parts):
            continue
        if not p.is_file() or str(relative) in {"release_manifest.json", "validation_report.json"}:
            continue
        data = p.read_bytes()
        row = dict(old.get(str(relative), {}))
        row.update(path=str(relative), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        files.append(row)
    manifest["files"] = files
    manifest["scope"] = "Core benchmark source, retained datasets and checkpoints, and regenerable Git LFS transport metadata."
    manifest["distribution_tools_version"] = "0.1.0"
    manifest["original_artifact_bytes_modified"] = False
    temporary = path.with_name("release_manifest.mavla-tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    print(f"Recorded {len(files)} source/metadata files; large artifact manifest preserved.")


if __name__ == "__main__":
    main()
