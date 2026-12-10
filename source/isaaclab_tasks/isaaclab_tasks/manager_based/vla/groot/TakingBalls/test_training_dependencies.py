"""Scheduling cannot bypass unfinished validation or depend on its success rate."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from training_dependencies import validation_dependency


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.run = Path('/test/pi05')
        self.state = dict(pid=123, start_ticks='456', stage='waiting_for_training')
        self.records = {self.run/'validation_status.json': self.state}

    def call(self, ticks=lambda pid: '456'):
        records = self.records
        with patch.object(Path, 'read_text', lambda path: json.dumps(records[path])):
            return validation_dependency(self.run, (123, '456'), ticks)

    def complete(self):
        cases = [dict(case=c) for c in (26, 34, 36)]
        self.state.update(stage='candidate_validated', completed_cases=3, prescribed_cases=3)
        self.records[self.run/'validation/evaluation_spec.json'] = dict(controller='pi05', partition='train', cases=cases)
        self.records[self.run/'validation/summary.json'] = dict(completed_cases=3, prescribed_cases=3,
            passed=0, results=[dict(case=c) for c in cases])

    def test_live_wait_and_reused_or_dead_owner(self):
        self.assertIsNone(self.call())
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            self.call(lambda pid: 'different')
        def missing(pid):
            raise FileNotFoundError(pid)
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            self.call(missing)

    def test_changed_owner_and_failure_fail_closed(self):
        self.state['pid'] = 124
        with self.assertRaisesRegex(RuntimeError, 'identity'):
            self.call()
        self.state.update(pid=123, stage='failed', error='test')
        with self.assertRaisesRegex(RuntimeError, 'dependency failed'):
            self.call()

    def test_full_zero_success_validation_releases_dependency(self):
        self.complete()
        with patch.object(Path, 'read_bytes', return_value=b'fixture'):
            report = self.call()
        self.assertEqual(report['passed'], 0)
        self.assertEqual(report['completed_cases'], 3)

    def test_incomplete_or_mismatched_cases_rejected(self):
        self.complete()
        summary = self.records[self.run/'validation/summary.json']
        summary['completed_cases'] = 2
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            self.call()
        summary['completed_cases'] = 3
        summary['results'][2]['case'] = dict(case=999)
        with self.assertRaisesRegex(RuntimeError, 'inconsistent'):
            self.call()


if __name__ == '__main__':
    unittest.main()
