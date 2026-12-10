from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("aggregate_takingballs_paper_tables.py")


class AggregationTest(unittest.TestCase):
    def test_incomplete_is_not_rendered_as_zero_and_zero_established_is_na(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoints = {"north": {"absolute_path": "/n", "sha256": "n"},
                           "south": {"absolute_path": "/s", "sha256": "s"}}
            (root / "task_eval_contract.json").write_text(json.dumps({
                "heldout_cases": [{"seed": 1}], "vla_checkpoints": {"groot": checkpoints}
            }))
            (root / "evaluation_manifest.json").write_text(json.dumps({
                "backbones": ["groot"], "rollouts_per_cell": 20
            }))
            episode = root / "runs/groot/reference_memory_off/1"
            episode.mkdir(parents=True)
            (episode / "episode_summary.json").write_text(json.dumps({
                "backbone": "groot", "condition": "reference_memory_off", "seed": 1,
                "checkpoint_hashes": checkpoints, "valid_for_table": True,
                "full_task_success": False, "failure_category": "basic manipulation",
            }))
            (episode / "dependency_events.jsonl").write_text("")
            subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)], check=True)
            table2 = (root / "TABLE2.md").read_text()
            table3 = (root / "TABLE3.md").read_text()
            self.assertIn("0/1 of 20 | incomplete | incomplete | incomplete", table2)
            self.assertIn("| 0 | 0 | 0 | 0 | 0 | 0 | incomplete | incomplete | incomplete |", table3)
            self.assertEqual(json.loads((root / "status.json").read_text())["state"], "incomplete")

    def test_complete_zero_established_preservation_is_na(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoints = {"north": {"absolute_path": "/n", "sha256": "n"},
                           "south": {"absolute_path": "/s", "sha256": "s"}}
            seeds = list(range(20))
            (root / "task_eval_contract.json").write_text(json.dumps({
                "heldout_cases": [{"seed": seed} for seed in seeds],
                "vla_checkpoints": {"groot": checkpoints},
            }))
            (root / "evaluation_manifest.json").write_text(json.dumps({
                "backbones": ["groot"], "rollouts_per_cell": 20,
            }))
            for condition in ("reference_memory_off", "vlm_memory_off",
                              "reference_memory_on", "vlm_memory_on"):
                for seed in seeds:
                    episode = root / "runs/groot" / condition / str(seed)
                    episode.mkdir(parents=True)
                    (episode / "episode_summary.json").write_text(json.dumps({
                        "backbone": "groot", "condition": condition, "seed": seed,
                        "checkpoint_hashes": checkpoints, "valid_for_table": True,
                        "full_task_success": seed == 0, "failure_category": None if seed == 0 else "basic manipulation",
                    }))
                    (episode / "dependency_events.jsonl").write_text("")
            subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)], check=True)
            raw = json.loads((root / "TABLE3_RAW.json").read_text())
            for cell in raw["cells"].values():
                self.assertIsNone(cell["P"])
                self.assertEqual(cell["status"], "complete")
            self.assertIn("| N/A | N/A | complete |", (root / "TABLE3.md").read_text())
            self.assertEqual(json.loads((root / "status.json").read_text())["state"], "complete")


if __name__ == "__main__":
    unittest.main()
