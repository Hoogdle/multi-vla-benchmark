"""Public command line; importing it starts no simulator or policy server."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from .project import contained, digest, find_root, is_lfs_pointer, load_json
from .runtime import environment, isaac_root, prepare, selected_records, state_root


def emit(data):
    print(json.dumps(data, indent=2, ensure_ascii=False))


def doctor(root, *, runtime=False, isaaclab=None, task=None):
    checks = []
    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    registry = load_json(root / "configs/tasks.json")
    check("task_registry", len(registry) == 5, list(registry))
    for name, entry in registry.items():
        if task and name != task:
            continue
        for kind in ("expert", "learned"):
            check(f"{name}.{kind}", contained(root, entry[kind]).is_file(), entry[kind])
    check("python", sys.version_info >= (3, 11), sys.version.split()[0])
    if runtime:
        isaaclab = isaac_root(isaaclab)
        check("isaaclab_checkout", (isaaclab / "isaaclab.sh").is_file(), isaaclab)
        marker = isaaclab / ".mavla_install.json"
        check("benchmark_installed", marker.is_file(), "mavla install --apply")
        installed = load_json(marker) if marker.is_file() else {}
        check("installed_source_current", installed.get("release_manifest_sha256") == digest(root / "release_manifest.json"), "rerun mavla install --apply after source updates")
        selected = selected_records(root, task)
        missing = [r["path"] for r in selected if not (root / r["path"]).is_file() or is_lfs_pointer(root / r["path"]) or (root / r["path"]).stat().st_size != r["bytes"]]
        check("artifacts_hydrated", not missing, {"files": len(selected), "missing": missing[:8]})
        status_path = state_root(root) / "prepared.json"
        status = load_json(status_path) if status_path.is_file() else {}
        coverage = all(r["path"] in status.get("files", {}) for r in selected)
        check("runtime_metadata", coverage and status.get("status") == "ready" and status.get("isaaclab_root") == str(isaaclab), status_path)
        executable = os.environ.get("MAVLA_ISAAC_PYTHON", sys.executable)
        check("isaac_python", Path(executable).is_file(), executable)
        if Path(executable).is_file():
            probe = subprocess.run([executable, "-c", "import importlib.util,json; print(json.dumps({n:importlib.util.find_spec(n) is not None for n in ['isaacsim','torch','gymnasium']}))"],
                                   env=environment(root, isaaclab), capture_output=True, text=True, timeout=30)
            try:
                available = json.loads(probe.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                available = {}
            check("simulator_dependencies", probe.returncode == 0 and all(available.get(n) for n in ("isaacsim", "torch", "gymnasium")), available or probe.stderr[-1000:])
    return {"status": "pass" if all(c["ok"] for c in checks) else "fail", "root": str(root), "scope": "runtime_installation_and_artifact_paths" if runtime else "source_layout", "checks": checks,
            "inference_or_training_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mavla", description=__doc__)
    parser.add_argument("--root", type=Path)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("list")
    p = subs.add_parser("catalog"); p.add_argument("--task"); p.add_argument("--kind", choices=("datasets", "checkpoints"))
    p = subs.add_parser("doctor"); p.add_argument("--runtime", action="store_true"); p.add_argument("--isaaclab-root", type=Path); p.add_argument("--task")
    p = subs.add_parser("install"); p.add_argument("--isaaclab-root", type=Path); p.add_argument("--apply", action="store_true"); p.add_argument("--backup-existing", action="store_true")
    p = subs.add_parser("prepare"); p.add_argument("--isaaclab-root", type=Path); p.add_argument("--apply", action="store_true"); p.add_argument("--task")
    p = subs.add_parser("run"); p.add_argument("--task", required=True); p.add_argument("--entry", choices=("expert", "learned"), default="expert"); p.add_argument("--isaaclab-root", type=Path); p.add_argument("--dry-run", action="store_true"); p.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        root = find_root(args.root)
        registry = load_json(root / "configs/tasks.json")
        if getattr(args, "task", None) and args.task not in registry:
            raise ValueError(f"Unknown task {args.task}; choose from {', '.join(registry)}")
        if args.command == "list":
            emit(registry)
        elif args.command == "catalog":
            entries = load_json(root / "artifact_catalog.json")["entries"]
            emit([{k: v for k, v in e.items() if k != "source"} for e in entries if (not args.task or e["task"] in {args.task, "_shared"}) and (not args.kind or e["category"] == args.kind)])
        elif args.command == "doctor":
            result = doctor(root, runtime=args.runtime, isaaclab=args.isaaclab_root, task=args.task); emit(result)
            return 0 if result["status"] == "pass" else 1
        elif args.command == "install":
            target = isaac_root(args.isaaclab_root)
            command = [sys.executable, str(root / "tools/install_into_isaaclab.py"), "--isaaclab-root", str(target)]
            if args.apply: command.append("--apply")
            if args.backup_existing: command.append("--backup-existing")
            return subprocess.call(command)
        elif args.command == "prepare":
            emit(prepare(root, isaac_root(args.isaaclab_root), apply=args.apply, task=args.task))
        else:
            target = isaac_root(args.isaaclab_root)
            script = contained(target, registry[args.task][args.entry])
            if not script.is_file():
                raise ValueError(f"Task entrypoint is not installed: {script}; run mavla install --apply")
            remaining = args.script_args[1:] if args.script_args[:1] == ["--"] else args.script_args
            command = [os.environ.get("MAVLA_ISAAC_PYTHON", sys.executable), str(script), *remaining]
            if args.dry_run:
                emit({"command": command, "cwd": str(target), "artifact_view": str(state_root(root) / "artifacts"), "starts_simulator": False})
            else:
                return subprocess.call(command, cwd=target, env=environment(root, target))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"mavla: {exc}", file=sys.stderr)
        return 2
