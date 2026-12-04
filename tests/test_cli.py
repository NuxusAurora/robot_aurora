import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core.interfaces.robot_state import TelemetrySample

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_simulation.py"


class CommandLineTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("NB01_TEST_VIEWER") == "1", "opt in to real desktop windows")
    def test_three_native_viewer_processes_close_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            for attempt in range(3):
                with self.subTest(attempt=attempt):
                    result = subprocess.run([sys.executable, str(SCRIPT), "--viewer", "--steps", "120",
                                             "--output-root", td], capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            reports = list(Path(td).glob("*/run.json"))
            self.assertEqual(len(reports), 3)
            for p in reports:
                report = json.loads(p.read_text())
                self.assertEqual(report["status"], "completed")
                self.assertGreater(report["viewer_syncs"], 1)

    def test_viewer_unavailable_display_reports_failure_without_hanging(self):
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "DISPLAY": ":65534", "WAYLAND_DISPLAY": "nb01-missing-display"}
            result = subprocess.run([sys.executable, str(SCRIPT), "--viewer", "--steps", "2",
                                     "--output-root", td], env=env, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            report_path, = Path(td).glob("*/run.json")
            report = json.loads(report_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("display", report["error"])

    def test_log_readback_final_partial_interval_and_repeat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for _ in range(2):
                subprocess.run([sys.executable, str(SCRIPT), "--steps", "13", "--log-every", "5",
                                "--output-root", td], cwd=td, capture_output=True, check=True)
            runs = sorted(root.iterdir())
            self.assertEqual(len(runs), 2)
            trajectories = []
            for directory in runs:
                report = json.loads((directory / "run.json").read_text())
                raw = (directory / "states.jsonl").read_bytes()
                records = [TelemetrySample.model_validate_json(line) for line in raw.splitlines()]
                self.assertEqual(report["states_sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(report["episode_id"], directory.name)
                self.assertEqual({r.state.episode_id for r in records}, {directory.name})
                self.assertEqual([r.step for r in records], [0, 5, 10, 13])
                self.assertEqual(report["status"], "completed")
                self.assertEqual(report["samples"], len(records))
                self.assertEqual(report["viewer_syncs"], 0)
                self.assertTrue(report["control_targets_unchanged"])
                for row in records:
                    self.assertAlmostEqual(row.state.timestamp, row.step * report["model"]["timestep_s"])
                trajectories.append([r.model_dump(exclude={"state": {"episode_id"}}) for r in records])
            self.assertEqual(trajectories[0], trajectories[1])

    def test_invalid_inputs_create_no_episode(self):
        with tempfile.TemporaryDirectory() as td:
            for flag, value in [("--steps", "0"), ("--log-every", "-1"), ("--lift-m", "nan")]:
                result = subprocess.run([sys.executable, str(SCRIPT), flag, value, "--output-root", td],
                                        cwd=td, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            self.assertEqual(list(Path(td).iterdir()), [])
