import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from coordinated import BOUNDS, phase_weights
from experiment import (ARTIFACTS, PARENT_FILES, ResearchEnv, TRAIN, flight, full_trial, jump, sha256)
from landing import execute_and_power_down
from core.guardian.safety import MAX_TARGET_SPEED, Guardian, SafetyTrip
from core.locomotion.protocol import MotionCorrection
from simulation.motion_env import MotionEnv


class ExperimentTests(unittest.TestCase):
    def test_experiment_removes_motion_veto_and_preserves_engine_force_limits(self):
        official = MotionEnv("standard")
        env = ResearchEnv("isolated")
        original_force = official.model.actuator_forcerange.copy()
        command = dict(action="jump_in_place", sequence_id=1, timeout_steps=100)
        env.submit_motion(command)
        official.submit_motion(command)
        correction = MotionCorrection.from_array(np.array([0., 0., 0., 1., 0., 0.] * 2))
        index = env.spinal.motion_axes[3]
        prior = env.data.ctrl[index]
        env.step(correction=correction)
        official.step(correction=correction)
        self.assertGreater(env.data.ctrl[index] - prior, .7)
        self.assertLessEqual(official.data.ctrl[index] - prior, MAX_TARGET_SPEED * .002 + 1e-12)
        self.assertIs(type(official.guardian), Guardian)
        np.testing.assert_array_equal(env.model.actuator_forcerange, original_force)
        self.assertLessEqual(abs(env.data.actuator_force[index]), original_force[index, 1])

    def test_watchdog_still_latches_at_its_deadline(self):
        env = ResearchEnv("watchdog")
        env.submit_motion(dict(action="jump_in_place", sequence_id=1, timeout_steps=1))
        neutral = MotionCorrection.from_array(np.zeros(12))
        env.step(correction=neutral)
        with self.assertRaisesRegex(SafetyTrip, "timeout at step 1"):
            env.step(correction=neutral)
        self.assertFalse(env.control_status()["actuation_enabled"])

    def test_emergency_stop_still_disables_actuators_without_advancing_time(self):
        env = ResearchEnv("operator-stop")
        env.step()
        before = env.data.time
        env.submit(dict(action="emergency_stop", sequence_id=1))
        with self.assertRaises(SafetyTrip):
            env.step()
        self.assertEqual(env.data.time, before)
        self.assertEqual(env.control_status()["max_abs_actuator_torque_nm"], 0.)
        self.assertFalse(env.control_status()["actuation_enabled"])

    def test_real_replay_and_neural_weights(self):
        weights = phase_weights(np.full(len(BOUNDS), .5), gain=2.)
        launched = flight(weights, TRAIN, 2.)
        full = full_trial(weights, TRAIN, 2.)
        self.assertEqual(full["initial_quiet_ticks"], 250)
        self.assertGreater(full["steps"], 250)
        self.assertGreaterEqual(full["clearance_m"], launched["clearance_m"] - 1e-9)

    def test_shutdown_requires_matching_independent_pass(self):
        path = ARTIFACTS / PARENT_FILES[0]
        self.assertIsInstance(jump.JumpActor.load(path, sha256(path)), jump.PhaseJumpActor)
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory) / "decision.json"
            output = Path(directory) / "shutdown.json"
            evidence.write_text(json.dumps(dict(target_m=.25, model=sha256(path), full_trials=[])))
            with self.assertRaisesRegex(ValueError, "independent"):
                execute_and_power_down(path, evidence, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
