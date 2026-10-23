"""Protocol checks for the model-free, two-human arena mode."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNS = {
    "othello": "othello_4_state_space_fixed_fixed-v4_perf-v1_seed42",
    "mancala": "mancala_4_external_validity_mancala-v1_native-mcts-v2_seed42",
    "connect4": "connect4_7x6_state_space_fixed_fixed-v4_placement-v1_seed42",
    "hex": "hex_4_state_space_fixed_fixed-v4_placement-v1_seed42",
}
PREFIX = "@@AZ_UI@@"


def next_state(process: subprocess.Popen) -> dict:
    while True:
        line = process.stdout.readline()
        if not line:
            raise AssertionError("worker exited before sending a state")
        if line.startswith(PREFIX):
            message = json.loads(line[len(PREFIX):])
            if message["type"] == "fatal":
                raise AssertionError(message["message"])
            if message["type"] == "state":
                return message["state"]


def send(process: subprocess.Popen, command: str, action: int | None = None) -> dict:
    payload = {"command": command}
    if action is not None:
        payload["action"] = action
    process.stdin.write(json.dumps(payload) + "\n")
    process.stdin.flush()
    return next_state(process)


class LocalMultiplayerTests(unittest.TestCase):
    def test_both_sides_can_play_without_a_checkpoint(self):
        for game, dirname in RUNS.items():
            with self.subTest(game=game):
                process = subprocess.Popen(
                    [sys.executable, "-u", str(ROOT / "play_trained_model_worker.py"),
                     "--mode", "human-human", "--run-dir", str(ROOT / "experiments" / dirname)],
                    cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, encoding="utf-8",
                )
                try:
                    initial = next_state(process)
                    self.assertEqual(initial["mode"], "human-human")
                    self.assertEqual(initial["turn"], "human")
                    self.assertEqual(initial["current_player"], 1)
                    self.assertTrue(initial["valid_actions"])
                    first = send(process, "move", initial["valid_actions"][0])
                    self.assertEqual(first["turn"], "human")
                    self.assertEqual(first["move_count"], 1)
                    second = send(process, "move", first["valid_actions"][0])
                    self.assertEqual(second["move_count"], 2)
                    undone = send(process, "undo")
                    self.assertEqual(undone["move_count"], 1)
                    self.assertEqual(undone["board"], first["board"])
                    reset = send(process, "reset")
                    self.assertEqual(reset["move_count"], 0)
                    self.assertEqual(reset["board"], initial["board"])
                    self.assertEqual(reset["current_player"], 1)
                finally:
                    process.stdin.write('{"command":"quit"}\n')
                    process.stdin.flush()
                    process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0)

    def test_hex_match_reaches_a_real_result(self):
        dirname = RUNS["hex"]
        process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "play_trained_model_worker.py"),
             "--mode", "human-human", "--run-dir", str(ROOT / "experiments" / dirname)],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8",
        )
        try:
            state = next_state(process)
            for _ in range(16):
                if state["terminal"]:
                    break
                state = send(process, "move", state["valid_actions"][0])
            self.assertTrue(state["terminal"])
            self.assertIn(state["outcome"], {"first_win", "second_win"})
            self.assertEqual(state["turn"], "finished")
        finally:
            process.stdin.write('{"command":"quit"}\n')
            process.stdin.flush()
            process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0)


if __name__ == "__main__":
    unittest.main()
