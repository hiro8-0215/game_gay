"""Display-only checks for piped training progress."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_all_experiments import _tee_child_output


class _Child:
    def __init__(self, output: bytes):
        self.stdout = io.BytesIO(output)


class ProgressOutputTests(unittest.TestCase):
    def test_progress_refreshes_are_compact_but_log_is_lossless(self):
        raw = (
            b"Training Net:  98%|#########8| 980/1000 [01:51<00:02, 8.8it/s]\r"
            b"Training Net: 100%|##########| 1000/1000 [01:53<00:00, 8.8it/s]\r"
            b"\n2026-10-12 INFO Starting Iter #2\n"
        )
        terminal = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "training.log"
            with patch("sys.stdout", terminal), patch(
                "run_all_experiments.shutil.get_terminal_size",
                return_value=__import__("os").terminal_size((48, 24)),
            ):
                _tee_child_output(_Child(raw), log_path)
            self.assertEqual(log_path.read_bytes(), raw)

        shown = terminal.getvalue()
        self.assertIn("Training Net: 98% 980/1000", shown)
        self.assertIn("Training Net: 100% 1000/1000", shown)
        self.assertNotIn("########", shown)
        self.assertIn("Starting Iter #2", shown)
        for row in shown.split("\r"):
            self.assertLessEqual(len(row.split("\n", 1)[0]), 47)


if __name__ == "__main__":
    unittest.main()
