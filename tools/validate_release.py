#!/usr/bin/env python3
"""Read-only integrity and Python syntax checks for the code-only release."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

FORBIDDEN_SUFFIXES = {".pdf", ".mp4", ".mov", ".avi", ".mkv", ".pt", ".pth", ".pkl", ".pickle", ".safetensors", ".ckpt", ".parquet", ".arrow", ".log", ".jsonl", ".pyc", ".zip", ".tar", ".gz"}
SECRET_PATTERN = re.compile(r"(?:hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9]{35,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    errors = []
    python_count = 0
    project_imports = 0
    total = 0
    manifest = json.loads((root / "release_manifest.json").read_text())
    recorded = {row["path"]: row for row in manifest["files"]}
    skip = {"datasets", "checkpoints", "artifact_parts", ".git", ".runtime", ".support", "__pycache__", ".pytest_cache", "build", "dist", ".venv"}
    paths = []
    for directory, dirs, names in os.walk(root):
        paths.extend(Path(directory) / d for d in dirs if (Path(directory) / d).is_symlink() and d not in skip)
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.endswith(".egg-info"))
        paths.extend(Path(directory) / name for name in names)
    for p in sorted(paths):
        rel = str(p.relative_to(root))
        if p.relative_to(root).parts[0] in {"datasets", "checkpoints", "artifact_parts"}:
            continue  # Streamed artifact verification is provided by manage_artifacts.py.
        if any(part in {".git", ".runtime", ".support", "__pycache__", ".pytest_cache", "build", "dist", ".venv"} or part.endswith(".egg-info") for part in p.relative_to(root).parts):
            continue
        if p.is_symlink():
            errors.append(f"Symbolic link: {rel}")
        if not p.is_file():
            continue
        total += p.stat().st_size
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"Excluded artifact type: {rel}")
        if p.stat().st_size > 50 * 1024**2:
            errors.append(f"File exceeds release size limit: {rel}")
        if p.suffix in {".py", ".md", ".sh", ".json", ".toml", ".txt", ".yaml", ".yml"} or p.name in {".gitignore", ".env.example"}:
            text = p.read_text()
            if SECRET_PATTERN.search(text):
                errors.append(f"Possible credential in {rel}; inspect locally")
            if p.suffix == ".py":
                python_count += 1
                try:
                    tree = ast.parse(text, filename=rel)
                    for node in ast.walk(tree):
                        modules = []
                        if isinstance(node, ast.Import):
                            modules = [alias.name for alias in node.names]
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            modules = [node.module]
                        for module in modules:
                            prefixes = ("isaaclab_tasks.manager_based.vla.",) + tuple(
                                "isaaclab_tasks.manager_based.manipulation." + name
                                for name in ("FlipBoxes_v2", "CoverObjects_FourAgents_v2", "PegInHole_Eash_Desk_v3", "PegInHole_Middle_Chair_v1", "TakingBalls")
                            )
                            if not module.startswith(prefixes):
                                continue
                            project_imports += 1
                            target = root / "source/isaaclab_tasks" / Path(*module.split("."))
                            if not target.is_dir() and not target.with_suffix(".py").is_file():
                                errors.append(f"Missing project import: {rel}: {module}")
                        if rel != "tools/validate_release.py" and isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(("/home/delee", "/home/ai-core", "/gpfsai/home/ai-core", "/home/unist")):
                            errors.append(f"Machine-specific path literal: {rel}:{node.lineno}")
                except SyntaxError as exc:
                    errors.append(f"Syntax error: {rel}:{exc.lineno}: {exc.msg}")
        if rel in recorded:
            if hashlib.sha256(p.read_bytes()).hexdigest() != recorded[rel]["sha256"]:
                errors.append(f"SHA-256 mismatch: {rel}")
        elif rel not in {"release_manifest.json", "validation_report.json"}:
            errors.append(f"Unmanifested file: {rel}")
    for rel in recorded:
        if not (root / rel).is_file():
            errors.append(f"Missing file: {rel}")
    result = {"status": "pass" if not errors else "fail", "python_files": python_count, "project_imports_checked": project_imports, "tracked_files": len(recorded), "total_bytes": total, "errors": errors,
              "scope": "Source syntax, project imports, hashes, file types, sizes, symlinks, credential patterns. Large artifacts are verified separately with manage_artifacts.py. No simulator/model execution is claimed."}
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
