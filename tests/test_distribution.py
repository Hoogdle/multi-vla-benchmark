"""CPU-only distribution tests with fictitious historical paths and tiny files."""
from __future__ import annotations
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mavla.cli import main
from mavla.project import atomic_json, contained, digest, find_root
from mavla.relocation import Resolver
from mavla.runtime import environment, prepare


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mavla-distribution-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repository with spaces"
        self.root.mkdir()
        (self.root / "source/isaaclab_tasks").mkdir(parents=True)
        (self.root / "configs").mkdir()
        self.isaac = Path(self.tmp.name) / "clean simulator"
        self.isaac.mkdir()
        (self.isaac / "isaaclab.sh").touch()
        atomic_json(self.isaac / ".mavla_install.json", {"schema": 1})
        atomic_json(self.root / "release_manifest.json", {"files": []})
        atomic_json(self.root / "configs/legacy_layouts.json", {"workspace_roots": ["/archived/workspace"], "isaaclab_subdirectory": "IsaacLab"})
        atomic_json(self.root / "configs/tasks.json", {"Example": {"expert": "scripts/example.py", "learned": "scripts/example.py"}})
        entries = [
            {"task": "Example", "source": "/archived/workspace/IsaacLab/dataset", "destination": "datasets/Example/data"},
            {"task": "_shared", "source": "/archived/model", "destination": "checkpoints/_shared/base", "model_id": "Example/base", "revision": "abc"},
        ]
        atomic_json(self.root / "artifact_catalog.json", {"entries": entries})
        files = {
            "datasets/Example/data/images/one.png": b"tiny image fixture",
            "datasets/Example/data/train.json": json.dumps({"images": ["/archived/workspace/IsaacLab/dataset/images/one.png"], "provenance": "/archived/workspace/older_experiment"}).encode(),
            "datasets/Example/data/train.jsonl": json.dumps({"image": "images/one.png"}).encode() + b"\n",
            "checkpoints/_shared/base/config.json": b'{"model_type":"fixture"}',
            "checkpoints/Example/adapter/adapter_config.json": b'{"base_model_name_or_path":"Example/base"}',
        }
        self.files = files
        rows = []
        for relative, data in files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rows.append({"path": relative, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        atomic_json(self.root / "artifact_manifest.json", {"files": rows})

    def test_project_finds_arbitrary_checkout(self):
        self.assertEqual(find_root(self.root), self.root)
        with self.assertRaises(ValueError):
            contained(self.root, "../escape")

    def test_prefix_boundary_and_unknown_provenance(self):
        view = self.root / ".runtime/artifacts"
        resolver = Resolver(self.root, view, self.isaac)
        result = resolver.path("/archived/workspace/IsaacLab/dataset/images/one.png")
        self.assertEqual(result, str(view / "datasets/Example/data/images/one.png"))
        # dataset2 must not match the more specific dataset artifact alias.
        self.assertEqual(resolver.path("/archived/workspace/IsaacLab/dataset2/x"), str(self.isaac / "dataset2/x"))
        self.assertEqual(resolver.path("/archived/workspace/old/x"), "/archived/workspace/old/x")

    def test_prepare_plan_has_no_writes(self):
        result = prepare(self.root, self.isaac)
        self.assertEqual(result["status"], "plan")
        self.assertFalse((self.root / ".runtime").exists())

    def test_metadata_view_preserves_original_bytes_and_remaps(self):
        result = prepare(self.root, self.isaac, apply=True)
        self.assertEqual(result["status"], "ready")
        view = self.root / ".runtime/artifacts"
        data = json.loads((view / "datasets/Example/data/train.json").read_text())
        self.assertTrue(Path(data["images"][0]).is_file())
        self.assertTrue((view / "datasets/Example/data/images/one.png").is_symlink())
        adapter = json.loads((view / "checkpoints/Example/adapter/adapter_config.json").read_text())
        self.assertEqual(adapter["base_model_name_or_path"], str(view / "checkpoints/_shared/base"))
        self.assertEqual((self.isaac / "dataset").resolve(), view / "datasets/Example/data")
        for relative, original in self.files.items():
            self.assertEqual((self.root / relative).read_bytes(), original)
        self.assertEqual(prepare(self.root, self.isaac, apply=True)["status"], "ready")

    def test_runtime_metadata_edits_are_preserved(self):
        prepare(self.root, self.isaac, apply=True)
        path = self.root / ".runtime/artifacts/datasets/Example/data/train.json"
        path.write_text('{"user":"edit"}')
        with self.assertRaisesRegex(ValueError, "edited"):
            prepare(self.root, self.isaac, apply=True)
        self.assertEqual(path.read_text(), '{"user":"edit"}')

    def test_lfs_pointer_fails_before_building_view(self):
        (self.root / "datasets/Example/data/images/one.png").write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "git lfs pull"):
            prepare(self.root, self.isaac, apply=True)
        self.assertFalse((self.root / ".runtime").exists())

    def test_symlink_escape_is_rejected(self):
        outside = Path(self.tmp.name) / "unrelated"
        outside.mkdir()
        (self.root / "escape").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            contained(self.root, "escape/file")

    def test_launcher_quotes_paths_and_does_not_start_for_dry_run(self):
        script = self.isaac / "scripts/example.py"
        script.parent.mkdir(); script.write_text("raise RuntimeError('must not execute')")
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["--root", str(self.root), "run", "--task", "Example", "--isaaclab-root", str(self.isaac), "--dry-run", "--", "--output", "a file with spaces"])
        self.assertEqual(status, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["command"][-1], "a file with spaces")
        self.assertFalse(result["starts_simulator"])

    def test_launcher_returns_real_process_exit_status(self):
        script = self.isaac / "scripts/example.py"
        script.parent.mkdir(); script.write_text("import sys; sys.exit(7)")
        with patch.dict(os.environ, {"MAVLA_ISAAC_PYTHON": sys.executable}):
            self.assertEqual(main(["--root", str(self.root), "run", "--task", "Example", "--isaaclab-root", str(self.isaac)]), 7)

    def test_child_import_paths_prefer_new_checkout(self):
        env = environment(self.root, self.isaac)
        self.assertIn(str(self.isaac / "source/isaaclab_tasks"), env["PYTHONPATH"])
        self.assertEqual(env["MAVLA_RELEASE_ROOT"], str(self.root))

    def test_sequential_task_preparation_keeps_verified_coverage(self):
        path = self.root / "datasets/Second/data/info.json"
        path.parent.mkdir(parents=True); path.write_text('{"fixture":true}')
        catalog = json.loads((self.root / "artifact_catalog.json").read_text())
        catalog["entries"].append({"task": "Second", "source": "/archived/workspace/IsaacLab/second", "destination": "datasets/Second/data"})
        atomic_json(self.root / "artifact_catalog.json", catalog)
        manifest = json.loads((self.root / "artifact_manifest.json").read_text())
        manifest["files"].append({"path": str(path.relative_to(self.root)), "bytes": path.stat().st_size, "sha256": digest(path)})
        atomic_json(self.root / "artifact_manifest.json", manifest)
        prepare(self.root, self.isaac, apply=True, task="Example")
        prepare(self.root, self.isaac, apply=True, task="Second")
        status = json.loads((self.root / ".runtime/prepared.json").read_text())
        self.assertEqual(len(status["files"]), len(manifest["files"]))

    def test_existing_original_host_image_is_never_used_as_fallback(self):
        legacy = Path(self.tmp.name) / "old-host"
        legacy.mkdir(); image = legacy / "unknown.png"; image.write_bytes(b"must not be used")
        layouts = json.loads((self.root / "configs/legacy_layouts.json").read_text())
        layouts["workspace_roots"].append(str(legacy))
        atomic_json(self.root / "configs/legacy_layouts.json", layouts)
        target = self.root / "datasets/Example/data/train.json"
        target.write_text(json.dumps({"images": [str(image)]}))
        manifest = json.loads((self.root / "artifact_manifest.json").read_text())
        for row in manifest["files"]:
            if row["path"] == str(target.relative_to(self.root)):
                row.update(bytes=target.stat().st_size, sha256=digest(target))
        atomic_json(self.root / "artifact_manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "unresolved image"):
            prepare(self.root, self.isaac, apply=True)

    def test_new_release_can_be_under_the_same_historical_home(self):
        layouts = json.loads((self.root / "configs/legacy_layouts.json").read_text())
        layouts["workspace_roots"].append(str(self.root.parent))
        atomic_json(self.root / "configs/legacy_layouts.json", layouts)
        self.assertEqual(prepare(self.root, self.isaac, apply=True)["status"], "ready")


if __name__ == "__main__":
    unittest.main(verbosity=2)
