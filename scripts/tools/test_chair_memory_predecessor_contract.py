#!/usr/bin/env python3
"""Contract tests for Chair Memory-ON predecessor-gated access."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = (
    ROOT
    / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
    / "PegInHole_Middle_Chair_v1/task_contract.py"
)
spec = importlib.util.spec_from_file_location("chair_task_contract_under_test", CONTRACT)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = module
spec.loader.exec_module(module)
MemoryBank = module.MemoryBank


class MemoryBankPredecessorTest(unittest.TestCase):
    def fresh_waiting(self) -> MemoryBank:
        return MemoryBank(phase="await_access", stage_id=1)

    def test_future_agents_cannot_latch_or_receive_access(self) -> None:
        memory = self.fresh_waiting()
        self.assertFalse(memory.request_access("south_left", stage_id=1, value=True))
        self.assertFalse(memory.request_access("south_right", stage_id=1, value=True))
        self.assertEqual(
            memory.requested,
            {"north_left": False, "south_left": False, "south_right": False},
        )
        self.assertIsNone(memory.arbitrate())

    def test_declared_order_becomes_eligible_after_done(self) -> None:
        memory = self.fresh_waiting()
        self.assertTrue(memory.request_access("north_left", stage_id=1, value=True))
        self.assertEqual(memory.arbitrate(), "north_left")

        memory.owner = None
        memory.phase = "await_access"
        memory.stage_id += 1
        memory.done["north_left"] = True
        self.assertTrue(
            memory.request_access("south_left", stage_id=memory.stage_id, value=True)
        )
        self.assertEqual(memory.arbitrate(), "south_left")

        memory.owner = None
        memory.phase = "await_access"
        memory.stage_id += 1
        memory.done["south_left"] = True
        self.assertTrue(
            memory.request_access("south_right", stage_id=memory.stage_id, value=True)
        )
        self.assertEqual(memory.arbitrate(), "south_right")

    def test_arbiter_defensively_rejects_stale_ineligible_latch(self) -> None:
        memory = self.fresh_waiting()
        memory.requested["south_left"] = True
        self.assertIsNone(memory.arbitrate())
        self.assertIsNone(memory.owner)


if __name__ == "__main__":
    unittest.main()
