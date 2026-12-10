#!/usr/bin/env python3
"""Small, local integration test for LFS chunking and exact restoration."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('manage_artifacts',Path(__file__).with_name('manage_artifacts.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ArtifactTransportTest(unittest.TestCase):
    def test_lfs_parts_and_exact_restore(self):
        with tempfile.TemporaryDirectory(prefix='mavla-lfs-test-') as tmp:
            root=Path(tmp);subprocess.run(['git','-C',tmp,'init','-b','main'],check=True,capture_output=True)
            content=bytes(range(251))*9
            original=root/'checkpoints/Test/model.bin';original.parent.mkdir(parents=True);original.write_bytes(content)
            second=root/'checkpoints/Test/other.bin';second.write_bytes(content[::-1])
            duplicate=root/'checkpoints/Test/duplicate.bin';duplicate.write_bytes(content)
            manifest={'files':[{'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':module.digest(p)} for p in [original,second,duplicate]]}
            (root/'artifact_manifest.json').write_text(json.dumps(manifest))
            (root/'.gitignore').write_text('checkpoints/\n')
            module.verify(root,True)
            module.prepare_lfs(root,threshold=2048,part_bytes=1024)
            index=json.loads((root/'large_file_parts.json').read_text())
            self.assertEqual(len(index['files']),3)
            self.assertEqual([p['bytes'] for p in index['files'][0]['parts']],[1024,1024,211])
            subprocess.run(['git','-C',tmp,'check-ignore','--quiet','checkpoints/Test/model.bin'],check=True)
            for part in index['files'][0]['parts']:
                p=root/part['path']
                self.assertEqual(module.digest(p),part['sha256'])
                self.assertGreaterEqual(p.stat().st_nlink,2)
            original.unlink()  # This test created the temporary file above.
            second.unlink();duplicate.unlink()
            module.restore(root)
            self.assertEqual(original.read_bytes(),content)
            self.assertEqual(second.read_bytes(),content[::-1])
            self.assertEqual(duplicate.read_bytes(),content)
            module.verify(root,True)
            plan=module.compact_lfs(root)
            self.assertEqual(plan['status'],'plan')
            media=module.local_lfs_media(root)
            orphan=media/'ff'/'ff'/('f'*64)
            orphan.parent.mkdir(parents=True,exist_ok=True);orphan.write_bytes(b'unindexed object must survive')
            result=module.compact_lfs(root,apply=True)
            self.assertEqual(result['status'],'compacted')
            self.assertTrue(orphan.exists())
            self.assertEqual(original.read_bytes(),content)
            self.assertEqual(module.check_transport(root)['status'],'deferred')
            module.restore(root)  # Valid originals still work without transport copies.
            module.prepare_lfs(root,threshold=2048,part_bytes=1024)
            self.assertEqual(module.check_transport(root)['status'],'ready')
            original.unlink();second.unlink();duplicate.unlink()
            module.restore(root)
            self.assertEqual(original.read_bytes(),content)
            self.assertEqual(second.read_bytes(),content[::-1])
            self.assertEqual(duplicate.read_bytes(),content)

    def test_compaction_refuses_corrupt_original(self):
        with tempfile.TemporaryDirectory(prefix='mavla-lfs-test-') as tmp:
            root=Path(tmp);subprocess.run(['git','-C',tmp,'init','-b','main'],check=True,capture_output=True)
            p=root/'checkpoints/Test/model.bin';p.parent.mkdir(parents=True);p.write_bytes(b'a'*3000)
            (root/'artifact_manifest.json').write_text(json.dumps({'files':[{'path':str(p.relative_to(root)),'bytes':3000,'sha256':module.digest(p)}]}))
            module.prepare_lfs(root,threshold=2048,part_bytes=1024)
            index=json.loads((root/'large_file_parts.json').read_text())
            part=root/index['files'][0]['parts'][0]['path']
            p.write_bytes(b'b'*3000)
            with self.assertRaises(RuntimeError):module.compact_lfs(root,apply=True)
            self.assertTrue(part.is_file())

    def test_compaction_rejects_unsafe_object_id(self):
        with tempfile.TemporaryDirectory(prefix='mavla-lfs-test-') as tmp:
            root=Path(tmp);subprocess.run(['git','-C',tmp,'init','-b','main'],check=True,capture_output=True)
            protected=root/'keep.bin';protected.write_bytes(b'keep')
            index={'files':[{'path':'checkpoints/Test/model.bin','sha256':'a'*64,'parts':[{'path':'artifact_parts/test','bytes':4,'sha256':str(protected)}]}]}
            (root/'large_file_parts.json').write_text(json.dumps(index))
            with self.assertRaises(ValueError):module.compact_lfs(root,apply=True)
            self.assertEqual(protected.read_bytes(),b'keep')


if __name__=='__main__':unittest.main(verbosity=2)
