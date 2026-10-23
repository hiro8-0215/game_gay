"""Checks for model-free summaries and preservation of missing results."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analyze_saved_results import select_evaluations, summarize


class SavedAnalysisTests(unittest.TestCase):
    def test_summary_runs_without_any_site_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "experiments/run"
            run.mkdir(parents=True)
            (run / "run_config.json").write_text(json.dumps({"protocol": {
                "game": "hex", "size": 8, "seed": 43, "protocol_version": "fixed-v4"}}))
            (run / "metrics.jsonl").write_text(
                '{"iteration":1,"metrics_commit_state":"committed"}\n'
                '{"iteration":2,"metrics_commit_state":"pending"}\n')
            result = subprocess.run([
                sys.executable, "-S", str(Path(__file__).resolve().parents[1] / "analyze_saved_results.py"),
                "--summary-only", "--experiments-dir", str(root / "experiments"),
                "--output-dir", str(root / "output"),
            ], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads((root / "output/summary.json").read_text())["rows"][0]
            self.assertEqual(row["latest_committed_generation"], 1)
            self.assertIsNone(row["onset_generation"])
            self.assertEqual(row["status"], "not_evaluated")

    def test_explicit_anchor_does_not_silently_select_latest(self):
        values = [(Path(f"latest_vs_history_anchor_{a:06d}.json"), {
            "complete": True, "analysis_config": {"anchor_generation": a}}) for a in (150, 200)]
        selected = select_evaluations(values, 150, False)
        self.assertEqual(selected[0][1]["analysis_config"]["anchor_generation"], 150)
        self.assertEqual(select_evaluations(values, 300, False), [])

    def test_recent_supplement_does_not_replace_full_history(self):
        values = [(Path("latest_vs_history_anchor_000150.json"), {
            "complete": True, "analysis_config": {"anchor_generation": 150}}),
            (Path("latest_vs_history_anchor_000200_recent5.json"), {
                "complete": True, "analysis_config": {"anchor_generation": 200}})]
        self.assertEqual(select_evaluations(values, None, False)[0][1]["analysis_config"]["anchor_generation"], 150)

    def test_partial_evaluation_is_labelled_partial(self):
        row = summarize(Path("run"), {"game": "hex", "size": 8, "seed": 44}, [],
                        Path("evaluation.json"), {"complete": False,
                        "analysis_config": {"anchor_generation": 400}, "records": []})
        self.assertEqual(row["status"], "partial")
        self.assertIsNone(row["onset_generation"])


if __name__ == "__main__":
    unittest.main()
