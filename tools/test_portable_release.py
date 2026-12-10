#!/usr/bin/env python3
"""CPU-only checks for portable path adapters, installation, and team memory."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mavla_paths


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class PortableReleaseTests(unittest.TestCase):
    def test_path_configuration(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ISAACLAB_ROOT':tmp, 'MAVLA_GROOT_REPO':str(Path(tmp)/'model_repo')}, clear=True):
            self.assertEqual(mavla_paths.resolve_path('isaaclab','outputs/test'),str(Path(tmp)/'outputs/test'))
            self.assertEqual(mavla_paths.resolve_path('groot'),str(Path(tmp)/'model_repo'))

    def test_cover_artifact_boundary(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ISAACLAB_ROOT':tmp}, clear=True):
            Path(tmp,'isaaclab.sh').touch()
            p=ROOT/'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot/CoverObjects_FourAgents_v2/paths.py'
            module=load_file('release_cover_paths',p)
            self.assertEqual(module.artifact_path(module.RUN_ROOT/'evaluations/test'),module.RUN_ROOT/'evaluations/test')
            with self.assertRaises(ValueError):module.artifact_path(Path(tmp)/'escape')

    def test_memory_stage_and_dependency_gate(self):
        p=ROOT/'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot/CoverObjects_FourAgents_v2/task_contract.py'
        module=load_file('release_cover_contract',p)
        bank=module.MemoryBank()
        bank.accept_visual_decision(stage_id=0,decision='approve')
        self.assertEqual(bank.phase,'object_transfer')
        self.assertFalse(bank.request_verification())
        with self.assertRaises(ValueError):bank.publish(module.SOUTH[0],stage_id=0,ready=True,clear=True,done=True)
        for agent in module.SOUTH:bank.publish(agent,stage_id=bank.stage_id,ready=True,clear=True,done=True)
        self.assertTrue(bank.request_verification())
        self.assertEqual(bank.phase,'verify_object')
        self.assertEqual(module.MemoryBank(enabled=False).observation(),[0.0]*module.MEMORY_DIM)

    def test_installer_plan_apply_and_conflict(self):
        script=ROOT/'tools/install_into_isaaclab.py'
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            (target/'isaaclab.sh').touch()
            p=target/'source/isaaclab_tasks/isaaclab_tasks/__init__.py'
            p.parent.mkdir(parents=True)
            p.write_text('# Existing upstream initializer\n')
            command=[sys.executable,str(script),'--isaaclab-root',tmp]
            r=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertFalse((target/'mavla_paths.py').exists())
            r=subprocess.run(command+['--apply'],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(p.read_text(),'# Existing upstream initializer\n')
            helper=target/'mavla_paths.py'
            helper.write_text('# User modification\n')
            r=subprocess.run(command+['--apply'],capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(helper.read_text(),'# User modification\n')
            r=subprocess.run(command+['--apply','--backup-existing'],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            backups=list((target/'.multiagent_vla_backups').rglob('mavla_paths.py'))
            self.assertEqual(len(backups),1)
            self.assertEqual(backups[0].read_text(),'# User modification\n')


if __name__=='__main__':
    unittest.main(verbosity=2)
