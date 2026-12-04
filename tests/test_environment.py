import unittest

import numpy as np
from pydantic import ValidationError

from core.interfaces.robot_state import RobotState, TelemetrySample
from simulation.mujoco_env import MujocoEnv


class EnvironmentTests(unittest.TestCase):
    def test_lifted_robot_falls_and_lands_with_fixed_targets(self):
        e = MujocoEnv("drop", 0.10)
        initial = e.sample()
        self.assertFalse(initial.state.foot_contact.left or initial.state.foot_contact.right)
        initial_ctrl = e.data.ctrl.copy()
        first_contact = None
        for _ in range(250):
            e.step()
            sample = e.sample()
            if first_contact is None and (sample.state.foot_contact.left or sample.state.foot_contact.right):
                first_contact = sample.state.timestamp
        self.assertIsNotNone(first_contact)
        self.assertGreater(first_contact, 0.10)
        self.assertLess(first_contact, 0.18)
        self.assertAlmostEqual(sample.state.timestamp, 0.5, places=12)
        self.assertLess(sample.state.base_height, initial.state.base_height - 0.08)
        self.assertTrue(sample.state.foot_contact.left and sample.state.foot_contact.right)
        self.assertFalse(e.data.warning.number.any())
        np.testing.assert_array_equal(e.data.ctrl, initial_ctrl)

    def test_reset_restores_initial_snapshot(self):
        e = MujocoEnv("repeat")
        initial = e.sample()
        e.step()
        self.assertNotEqual(initial.state, e.sample().state)
        e.reset()
        self.assertEqual(initial, e.sample())
        self.assertEqual(TelemetrySample.model_validate_json(initial.model_dump_json()), initial)
        for bad in (-1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                e.reset(bad)

    def test_state_contract_rejects_invalid_measurements(self):
        state = MujocoEnv("contract").sample().state.model_dump()
        for invalid in [{"timestamp": float("nan")}, {"base_height": float("inf")},
                        {"joint_velocity": ()}, {"joint_position": (float("nan"),)*29},
                        {"orientation": (0., 0., 0., 0.)}, {"terrain_normal": (0., 0., 0.)},
                        {"episode_id": ""}, {"unknown": 0}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                RobotState.model_validate(state | invalid)
