import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core.interfaces.robot_state import TelemetrySample
from tests.safety.fixtures import stand, stop

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_simulation.py"


class GuardedCommandLineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "episodes"

    def run_commands(self, events):
        file = self.root / "commands.json"
        file.write_text(json.dumps([{"step": s, "command": c} for s, c in events]))
        return subprocess.run([sys.executable, str(SCRIPT), "--commands", str(file), "--steps", "50",
                               "--log-every", "10", "--output-root", str(self.output)],
                              cwd=self.root, capture_output=True, text=True, timeout=15)

    def read_report(self):
        path, = self.output.glob("*/run.json")
        report = json.loads(path.read_text())
        raw = (path.parent / "states.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), report["states_sha256"])
        samples = [TelemetrySample.model_validate_json(line) for line in raw.splitlines()]
        self.assertEqual(len(samples), report["samples"])
        return report, [sample.step for sample in samples]

    def test_requested_stop_saves_actual_final_step_and_action_events(self):
        events = [(0, stand(1, 40)), (15, stop(2)), (27, stop(1, emergency=True))]
        result = self.run_commands(events)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report, steps = self.read_report()
        self.assertEqual(steps, [0, 10, 20, 27])
        self.assertEqual(report["status"], "emergency_stopped")
        self.assertEqual(report["steps_completed"], 27)
        self.assertFalse(report["control_targets_unchanged"])
        self.assertEqual([(ev["step"], ev["action"]) for ev in report["control_events"]],
                         [(s, c["action"]) for s, c in events])
        self.assertFalse(report["control"]["actuation_enabled"])
        self.assertEqual(report["control"]["max_abs_actuator_torque_nm"], 0.)

    def test_watchdog_persists_fault_and_returns_failure(self):
        result = self.run_commands([(3, stand(1, 4))])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Guardian stopped the simulation: stand timeout at step 7", result.stderr)
        report, steps = self.read_report()
        self.assertEqual(steps, [0, 7])
        self.assertEqual((report["status"], report["steps_completed"]), ("safety_stopped", 7))
        self.assertEqual(report["control"]["stop_reason"], "stand timeout at step 7")
        self.assertFalse(report["control"]["actuation_enabled"])
        self.assertAlmostEqual(report["simulation_time_s"], .014)
        self.assertEqual(report["control"]["max_abs_actuator_torque_nm"], 0.)

    def test_invalid_schedules_rejected_before_episode_creation(self):
        for events in ([(0, stand(1, 0))], [(0, stand(1, 10)), (0, stop(2))],
                       [(50, stop(1))], [(0, stop(2)), (1, stop(1))],
                       [(0, stop(1, emergency=True)), (1, stand(2, 1))]):
            with self.subTest(events=events):
                self.assertNotEqual(self.run_commands(events).returncode, 0)
                self.assertFalse(self.output.exists())
