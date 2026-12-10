#!/usr/bin/env python3
"""Install only the benchmark additions into a separate IsaacLab checkout.

The default is a read-only plan. --apply copies files; differing existing files
are rejected before any writes. --backup-existing explicitly preserves those
files below the target checkout's .multiagent_vla_backups directory.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaaclab-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup-existing", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    target = args.isaaclab_root.expanduser().resolve()
    if not (target / "isaaclab.sh").is_file() or not (target / "source/isaaclab_tasks/isaaclab_tasks/__init__.py").is_file():
        parser.error("Target must be an installed IsaacLab checkout")
    manifest = json.loads((source / "release_manifest.json").read_text())
    selected = [row["path"] for row in manifest["files"] if row["path"].startswith("source/") or row["path"].startswith("scripts/tools/") or row["path"].startswith("scripts/environments/")]
    selected += ["mavla_paths.py"]
    if target == source:
        parser.error("Install into a separate IsaacLab checkout")
    conflicts = []
    pending = []
    for rel in selected:
        src, dst = source / rel, target / rel
        # Never traverse a legacy link into another working tree or the migration archive.
        for parent in [dst, *dst.parents]:
            if parent == target:
                break
            if parent.is_symlink():
                parser.error(f"Target contains a symbolic link: {parent}. Use a clean IsaacLab checkout.")
        if dst.exists() and digest(src) == digest(dst):
            continue
        if dst.exists():
            conflicts.append(rel)
        pending.append(rel)
    print(json.dumps({"target": str(target), "new_or_changed_files": len(pending), "conflicts": conflicts, "apply": args.apply}, indent=2))
    if not args.apply:
        return
    if conflicts and not args.backup_existing:
        parser.error("Differing files exist; use a clean checkout or explicitly pass --backup-existing")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for rel in pending:
        src, dst = source / rel, target / rel
        if dst.exists():
            backup = target / ".multiagent_vla_backups" / stamp / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, backup)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (target / ".mavla_install.json").write_text(json.dumps({
        "schema": 1, "release_root": str(source),
        "release_manifest_sha256": digest(source / "release_manifest.json"),
        "installed_files": selected,
    }, indent=2) + "\n")
    print(f"Installed {len(pending)} files. Source scripts/env.sh before running.")


if __name__ == "__main__":
    main()
