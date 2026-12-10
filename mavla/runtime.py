"""A regenerable metadata view: originals and large artifact bytes stay intact."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
from .project import atomic_json, contained, digest, is_lfs_pointer, load_json
from .relocation import Resolver

OPAQUE_JSON = {"tokenizer.json", "added_tokens.json", "special_tokens_map.json"}


def state_root(root):
    return Path(os.environ.get("MAVLA_STATE_ROOT", str(root / ".runtime"))).expanduser().resolve()


def isaac_root(explicit=None):
    value = explicit or os.environ.get("ISAACLAB_ROOT")
    if not value:
        raise ValueError("Set ISAACLAB_ROOT or pass --isaaclab-root to your separate IsaacLab installation")
    return Path(value).expanduser().resolve()


def environment(root, isaaclab):
    env = dict(os.environ)
    env.update(MAVLA_RELEASE_ROOT=str(root), MAVLA_CODE_ROOT=str(root), ISAACLAB_ROOT=str(isaaclab),
               MAVLA_ARTIFACT_ROOT=str(state_root(root) / "artifacts"), PYTHONDONTWRITEBYTECODE="1")
    paths = [root, *(isaaclab / "source" / name for name in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_mimic", "isaaclab_rl")),
             isaaclab / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot",
             isaaclab / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05",
             isaaclab / "scripts/tools", isaaclab / "scripts/environments/state_machine"]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    return env


def selected_records(root, task=None):
    records = load_json(root / "artifact_manifest.json")["files"]
    return [r for r in records if task is None or Path(r["path"]).parts[1] in {task, "_shared"}]


def prepare(root, isaaclab, *, apply=False, task=None):
    if not (isaaclab / "isaaclab.sh").is_file():
        raise ValueError(f"Not an IsaacLab checkout: {isaaclab}")
    marker = isaaclab / ".mavla_install.json"
    if not marker.is_file():
        raise ValueError("Run mavla install --apply into a clean IsaacLab checkout first")
    installed = load_json(marker)
    if installed.get("release_manifest_sha256") and installed["release_manifest_sha256"] != digest(root / "release_manifest.json"):
        raise ValueError("The source release changed since installation; rerun mavla install --apply")
    records = selected_records(root, task)
    view = state_root(root) / "artifacts"
    unavailable = []
    for row in records:
        source = contained(root, row["path"])
        if not source.is_file() or is_lfs_pointer(source) or source.stat().st_size != row["bytes"]:
            unavailable.append(row["path"])
    if unavailable:
        raise ValueError(f"{len(unavailable)} artifacts are missing/not hydrated. Run git lfs pull and python tools/manage_artifacts.py restore. First: {unavailable[0]}")
    if not apply:
        return {"status": "plan", "files": len(records), "view": str(view), "task": task, "original_artifacts_modified": False}
    previous_file = state_root(root) / "prepared.json"
    previous = load_json(previous_file) if previous_file.is_file() else {"files": {}}
    resolver = Resolver(root, view, isaaclab)
    same_context = previous.get("status") == "ready" and previous.get("isaaclab_root") == str(isaaclab) and previous.get("artifact_manifest_sha256") == digest(root / "artifact_manifest.json")
    outputs = dict(previous.get("files", {})) if same_context else {}
    missing_inputs = []
    metadata_files = 0

    def check_inputs(value, parent, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                check_inputs(v, parent, k)
        elif isinstance(value, list):
            for v in value:
                check_inputs(v, parent, key)
        elif isinstance(value, str) and key in {"image", "images"} and value.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            path = Path(value)
            path = path if path.is_absolute() else parent / path
            # Never accept an unresolved image merely because the original server
            # happens to still have that file. Only the released copy counts.
            try:
                rel = path.relative_to(view)
                exists = contained(root, rel).is_file()
            except ValueError:
                if path.is_relative_to(root):
                    exists = path.is_file()
                elif str(path).startswith(resolver.legacy_roots):
                    exists = False
                else:
                    exists = path.is_file()
            if not exists and len(missing_inputs) < 100:
                missing_inputs.append(str(path))

    for row in records:
        source = contained(root, row["path"])
        target = contained(view, row["path"], follow=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        transform = source.suffix in {".json", ".jsonl"} and source.name not in OPAQUE_JSON
        if not transform:
            if target.is_symlink():
                if target.resolve() != source:
                    raise ValueError(f"Existing runtime link differs; preserving it: {target}")
            elif target.exists():
                raise ValueError(f"Expected a runtime link; preserving existing file: {target}")
            else:
                target.symlink_to(os.path.relpath(source, target.parent))
            outputs[row["path"]] = {"kind": "link", "source_sha256": row["sha256"]}
            continue
        if target.exists() or target.is_symlink():
            old = previous.get("files", {}).get(row["path"])
            if target.is_symlink() or not old or digest(target) != old.get("sha256"):
                raise ValueError(f"Runtime metadata was edited; preserving it: {target}")
        if source.suffix == ".json":
            data = resolver.transform(load_json(source))
            check_inputs(data, target.parent)
            atomic_json(target, data)
        else:
            temporary = target.with_name(target.name + ".mavla-tmp")
            with source.open() as reader, temporary.open("x") as writer:
                for line in reader:
                    if not line.strip():
                        continue
                    data = resolver.transform(json.loads(line))
                    check_inputs(data, target.parent)
                    writer.write(json.dumps(data, ensure_ascii=False) + "\n")
            os.replace(temporary, target)
        outputs[row["path"]] = {"kind": "metadata", "sha256": digest(target), "source_sha256": row["sha256"]}
        metadata_files += 1
    aliases = install_artifact_aliases(root, view, isaaclab, resolver.rules)
    report = {"schema": 1, "status": "ready" if not missing_inputs else "incomplete", "task": task, "isaaclab_root": str(isaaclab),
              "artifact_view": str(view), "files": outputs, "metadata_files": metadata_files, "rewritten_path_fields": resolver.rewritten,
              "installed_artifact_aliases": aliases,
              "unmapped_provenance_paths": sorted(resolver.unmapped), "missing_image_inputs": missing_inputs,
              "original_artifacts_modified": False, "artifact_manifest_sha256": digest(root / "artifact_manifest.json")}
    atomic_json(previous_file, report)
    if missing_inputs:
        raise ValueError(f"Runtime view has {len(missing_inputs)} unresolved image references; inspect {previous_file}")
    return {k: v for k, v in report.items() if k != "files"}


def install_artifact_aliases(root, view, isaaclab, rules):
    """Expose the historical *relative* layout only in the new target checkout."""
    layouts = load_json(root / "configs/legacy_layouts.json")
    prefixes = [p + "/" + layouts["isaaclab_subdirectory"] + "/" for p in layouts["workspace_roots"]]
    planned = {}
    for rule in rules:
        if rule["kind"] != "artifact":
            continue
        for prefix in prefixes:
            if rule["source"].startswith(prefix):
                relative = rule["source"][len(prefix):]
                destination = contained(view, rule["target"], follow=False)
                if destination.is_dir():
                    planned[relative] = destination
    created = []
    for relative, destination in sorted(planned.items(), key=lambda item: len(Path(item[0]).parts)):
        alias = contained(isaaclab, relative, follow=False)
        if alias.is_symlink():
            if alias.resolve() != destination.resolve():
                raise ValueError(f"Existing artifact alias differs; preserving it: {alias}")
            created.append(relative)
            continue
        if alias.exists():
            raise ValueError(f"Existing artifact directory would be shadowed; preserving it: {alias}")
        # Reject writes through unrelated parent links into another working tree.
        for parent in alias.parents:
            if parent == isaaclab:
                break
            if parent.is_symlink():
                raise ValueError(f"Artifact alias has a linked parent; preserving it: {parent}")
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(os.path.relpath(destination, alias.parent), target_is_directory=True)
        created.append(relative)
    return created
