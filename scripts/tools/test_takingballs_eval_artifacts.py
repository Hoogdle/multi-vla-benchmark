from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from takingballs_eval_artifacts import archive_incomplete_evaluation


class ArchiveIncompleteEvaluationTest(unittest.TestCase):
    def test_archives_directory_and_log_and_leaves_canonical_paths_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "epoch_07"
            destination.mkdir()
            (destination / "partial.json").write_text("partial")
            log = root / "epoch_07.log"
            log.write_text("partial log")
            archived = archive_incomplete_evaluation(destination, log)
            self.assertEqual(len(archived), 2)
            self.assertFalse(destination.exists())
            self.assertFalse(log.exists())
            self.assertEqual(archived[0].joinpath("partial.json").read_text(), "partial")
            self.assertEqual(archived[1].read_text(), "partial log")

    def test_archives_orphan_log_without_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "epoch_07"
            log = root / "epoch_07.log"
            log.write_text("server failed before output creation")
            archived = archive_incomplete_evaluation(destination, log)
            self.assertEqual(len(archived), 1)
            self.assertFalse(log.exists())
            self.assertIn("_incomplete_", archived[0].name)


if __name__ == "__main__":
    unittest.main()
