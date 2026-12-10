"""Translate archived metadata paths without accessing archived machines."""
from __future__ import annotations
from pathlib import Path
from .project import load_json, contained


def alias_rules(root):
    catalog = load_json(root / "artifact_catalog.json")
    layouts = load_json(root / "configs/legacy_layouts.json")
    workspaces = layouts["workspace_roots"]
    isaac_roots = [p + "/" + layouts["isaaclab_subdirectory"] for p in workspaces]
    rules = {}
    def add(source, kind, target):
        source = source.rstrip("/")
        value = {"kind": kind, "target": target.rstrip("/")}
        if source in rules and rules[source] != value:
            raise ValueError(f"Conflicting relocation rule for {source}")
        rules[source] = value
    for entry in catalog["entries"]:
        source, target = entry["source"], entry["destination"]
        add(source, "artifact", target)
        # Canonical Blackwell paths and the A100 support tree's IsaacLab paths.
        if "/IsaacLab/" in source:
            suffix = source.split("/IsaacLab/", 1)[1]
            for prefix in isaac_roots:
                add(prefix + "/" + suffix, "artifact", target)
        if "/a100_support/" in source:
            suffix = source.split("/a100_support/", 1)[1]
            if not suffix.startswith("IsaacLab/"):
                for prefix in workspaces:
                    add(prefix + "/" + suffix, "artifact", target)
                    add(prefix + "/IsaacLab/outputs/" + suffix, "artifact", target)
        if "/a100_exact/" in source:
            suffix = source.split("/a100_exact/", 1)[1]
            if entry["task"] == "FlipBoxes" and suffix.startswith("runs/"):
                for prefix in isaac_roots:
                    add(prefix + "/logs/flipboxes_v2/a100_runs/" + suffix.removeprefix("runs/"), "artifact", target)
            elif entry["task"] == "CoverObjects":
                for prefix in isaac_roots:
                    add(prefix + "/coverobjects_runs/" + suffix, "artifact", target)
            elif entry["task"] == "ChairAssembly":
                for prefix in workspaces + isaac_roots:
                    add(prefix + "/chair_runs/" + suffix, "artifact", target)
            elif entry["task"] == "EasyDesk":
                for prefix in workspaces + isaac_roots:
                    add(prefix + "/desk_runs/" + suffix, "artifact", target)
        if entry.get("model_id"):
            name = entry["model_id"].split("/")[-1]
            for prefix in workspaces:
                add(prefix + "/models/" + name, "artifact", target)
                add(prefix + "/.cache/huggingface/hub/models--" + entry["model_id"].replace("/", "--") + "/snapshots/" + entry["revision"], "artifact", target)
    for prefix in isaac_roots:
        add(prefix, "isaaclab", "")
    return sorted(({"source": source, **value} for source, value in rules.items()), key=lambda r: len(r["source"]), reverse=True)


class Resolver:
    def __init__(self, root, artifact_root, isaaclab_root):
        self.root, self.artifact_root, self.isaaclab_root = root, artifact_root, isaaclab_root
        self.rules = alias_rules(root)
        self.legacy_roots = tuple(load_json(root / "configs/legacy_layouts.json")["workspace_roots"])
        catalog = load_json(root / "artifact_catalog.json")
        self.models = {e["model_id"]: e["destination"] for e in catalog["entries"] if e.get("model_id")}
        self.rewritten = 0
        self.unmapped = set()

    def path(self, value, key=""):
        if key in {"base_model_name_or_path", "base_model"} and value in self.models:
            self.rewritten += 1
            return str(contained(self.artifact_root, self.models[value], follow=False))
        if not value.startswith("/"):
            return value
        for rule in self.rules:
            source = rule["source"]
            if value == source or value.startswith(source + "/"):
                suffix = value[len(source):].lstrip("/")
                base = self.artifact_root if rule["kind"] == "artifact" else self.isaaclab_root
                relative = "/".join(p for p in (rule["target"], suffix) if p)
                result = str(contained(base, relative, follow=False))
                if result != value:
                    self.rewritten += 1
                return result
        if value.startswith(self.legacy_roots):
            self.unmapped.add(value)
        return value

    def transform(self, value, key=""):
        if isinstance(value, dict):
            return {k: self.transform(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.transform(v, key) for v in value]
        return self.path(value, key) if isinstance(value, str) else value
