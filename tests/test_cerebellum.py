import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from pydantic import ValidationError

from core.cerebellum.policy import StandingActor
from core.cerebellum.protocol import ANKLES, OBS_SIZE, OFFSET_LIMIT_RAD, ZERO, StandCorrection, StandObservation
from core.guardian.safety import SafetyTrip
from simulation.mujoco_env import MujocoEnv


class CerebellumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = MujocoEnv("protocol")

    def setUp(self):
        self.sim.reset()

    def test_observation_layout_includes_real_sensors_goal_and_action_history(self):
        sample = self.sim.last_verified_sample
        previous = StandCorrection.from_unit([.5, -1., .25, 1.])
        obs = StandObservation.from_sample(sample, previous, (.2, 0., 0.))
        self.assertEqual(len(obs.values), OBS_SIZE)
        self.assertEqual(obs.values[11:40], sample.state.joint_position)
        self.assertEqual(obs.values[40:69], sample.state.joint_velocity)
        self.assertEqual(obs.values[69:72], sample.pelvis_imu.angular_velocity)
        self.assertEqual(obs.values[85:88], (.2, 0., 0.))
        self.assertEqual(obs.values[-4:], (.5, -1., .25, 1.))
        for bad in ((0.,)*91, (float("nan"),)*92):
            with self.assertRaises(ValidationError):
                StandObservation(values=bad)

    def test_action_limits_reject_corrupt_or_unsupported_outputs(self):
        self.assertEqual(StandCorrection.from_unit([1., -1., 0., .5]).joint_offset,
                         (OFFSET_LIMIT_RAD, -OFFSET_LIMIT_RAD, 0., OFFSET_LIMIT_RAD/2))
        for bad in ((.1, .2), [0., 0., 1.01, 0.], [float("nan")]*4, [float("inf")]*4, [True]*4):
            with self.subTest(action=bad), self.assertRaises(ValueError):
                StandCorrection.from_unit(bad)
        with self.assertRaises(ValidationError):
            StandCorrection(joint_offset=(0.,)*4, foot_placement_offset=(0.1, 0.))

    def test_only_four_named_axes_move_through_spinal_rate_limit(self):
        s = self.sim
        s.submit({"action": "stand", "sequence_id": 1, "parameters": {"timeout_steps": 30}})
        before = s.data.ctrl.copy()
        s.step(correction=StandCorrection.from_unit([1., -1., 1., -1.]))
        expected = before.copy()
        ids = [s.model.actuator(name).id for name in ANKLES]
        expected[ids] += np.array([.002, -.002, .002, -.002])
        np.testing.assert_allclose(s.data.ctrl, expected, atol=1e-14)
        self.assertEqual(s.guardian.deadline_step, 30)
        s.submit({"action": "stop", "sequence_id": 2})
        with self.assertRaisesRegex(SafetyTrip, "active stand"):
            s.step(correction=ZERO)
        self.assertEqual(s.steps, 1)

    def test_forged_correction_and_guardian_veto_precede_motor_writes(self):
        for forged in (True, False):
            with self.subTest(forged=forged):
                s = self.sim
                s.reset()
                s.submit({"action": "stand", "sequence_id": 1, "parameters": {"timeout_steps": 20}})
                original = s.data.ctrl.copy()
                correction = ZERO
                if forged:
                    correction = ZERO.model_copy(update={"joint_offset": (10.,)*4})
                else:
                    s.data.qvel[s.robot.dof_indices[0]] = s.robot.limits[0].velocity_rad_s + .1
                with self.assertRaises(SafetyTrip):
                    s.step(correction=correction)
                self.assertEqual(s.steps, 0)
                self.assertFalse(s.control_status()["actuation_enabled"])
                np.testing.assert_array_equal(s.data.ctrl, original)

    def test_zero_offset_control_reproduces_the_original_standing_skill(self):
        s = self.sim
        samples = []
        for correction in (None, ZERO):
            s.reset(pitch_rad=.015)
            s.submit({"action": "stand", "sequence_id": 1, "parameters": {"timeout_steps": 40}})
            for _ in range(40):
                s.step(correction=correction)
            samples.append(s.last_verified_sample)
        self.assertEqual(samples[0], samples[1])

    def test_actor_round_trip_and_standalone_process(self):
        torch.manual_seed(101)
        actor = StandingActor().eval()
        obs = StandObservation.from_sample(self.sim.last_verified_sample)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "actor.pt"
            actor.save(path)
            loaded = StandingActor.load(path)
            self.assertEqual(actor.predict(obs), loaded.predict(obs))
            with self.assertRaises(FileExistsError):
                actor.save(path)
            code = ("import sys; from pathlib import Path; from core.cerebellum.policy import StandingActor; "
                    "from core.cerebellum.protocol import StandObservation; "
                    "print(StandingActor.load(Path(sys.argv[1])).predict("
                    "StandObservation.model_validate_json(sys.stdin.read())).model_dump_json()); "
                    "assert all(m not in sys.modules for m in ('stable_baselines3','gymnasium','mujoco'))")
            process = subprocess.run([sys.executable, "-c", code, str(path)], input=obs.model_dump_json(),
                                     text=True, capture_output=True, check=True, timeout=30)
            self.assertEqual(StandCorrection.model_validate_json(process.stdout), loaded.predict(obs))
            checkpoint = torch.load(path, weights_only=True)
            checkpoint["schema"] = "other-joint-order"
            wrong = Path(folder) / "wrong.pt"
            torch.save(checkpoint, wrong)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                StandingActor.load(wrong)

    def test_actor_saturates_finite_means_and_rejects_nonfinite_weights(self):
        actor = StandingActor()
        obs = StandObservation.from_sample(self.sim.last_verified_sample)
        with torch.no_grad():
            actor.net[-1].weight.zero_()
            actor.net[-1].bias.copy_(torch.tensor([100., -100., 200., -200.]))
        self.assertEqual(actor.predict(obs), StandCorrection.from_unit([1., -1., 1., -1.]))
        with torch.no_grad():
            actor.net[-1].bias[0] = float("inf")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            actor.predict(obs)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.pt"
            actor.save(path)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                StandingActor.load(path)
