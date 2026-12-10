"""Release discovery, bounded filesystem access, and streaming checksums."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path


def find_root(explicit=None):
    candidates = [explicit, os.environ.get("MAVLA_RELEASE_ROOT"), os.environ.get("MAVLA_CODE_ROOT"), Path.cwd(), Path(__file__).resolve().parents[1]]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        for parent in (path, *path.parents):
            if (parent / "release_manifest.json").is_file() and (parent / "source/isaaclab_tasks").is_dir():
                return parent
        if explicit:
            break
    raise ValueError("Cannot locate the release; pass --root /path/to/multiagent_vla")


def contained(root, relative, *, follow=True):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a repository-relative path: {relative}")
    result = root / relative
    if follow and not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its configured root: {relative}")
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    if is_lfs_pointer(path):
        raise ValueError(f"{path.name} is an LFS pointer; run git lfs pull first")
    return json.loads(path.read_text())


def is_lfs_pointer(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1\n")


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".mavla-tmp")
    with temporary.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)
