import unittest

import mujoco
import numpy as np

from core.guardian.safety import MAX_TARGET_SPEED, SafetyTrip
from core.locomotion.protocol import MotionCorrection
from simulation.motion_env import MotionEnv


class JumpTargetShapingTests(unittest.TestCase):
    def setUp(self):
        self.env = MotionEnv("jump-effort-test")
        self.correction = MotionCorrection.from_array(np.zeros(12))
        self.axis = self.env.model.actuator("waist_pitch_joint").id
        self.limit = self.env.robot.limits[self.axis]

    def select_motion(self, action):
        self.env.submit_motion(dict(action=action, sequence_id=1, timeout_steps=100))

    def simulate_request(self, demand, velocity=0.):
        env, axis, limit = self.env, self.axis, self.limit
        env.data.qpos[env.robot.qpos_indices[axis]] = (
            env.data.ctrl[axis] - (demand + limit.damping * velocity) / limit.stiffness
        )
        env.data.qvel[env.robot.dof_indices[axis]] = velocity
        mujoco.mj_forward(env.model, env.data)

    def test_reachable_waist_saturation_continues_the_jump(self):
        env = self.env
        self.select_motion("jump_in_place")
        self.simulate_request(self.limit.torque_nm[1] + .5)
        old = env.data.ctrl[self.axis]
        env.step(correction=self.correction)
        self.assertEqual(env.steps, 1)
        self.assertIsNone(env.guardian.stop_reason)
        self.assertLess(env.data.ctrl[self.axis], old)
        self.assertLessEqual(old - env.data.ctrl[self.axis], MAX_TARGET_SPEED * env.guardian.timestep)

    def test_lookahead_moves_the_target_before_the_hard_limit(self):
        env = self.env
        self.select_motion("jump_in_place")
        self.simulate_request(self.limit.torque_nm[1] - .25, velocity=-.25)
        state = env.sample().state
        targets = env.spinal.propose_jump(env._applied, env.guardian.timestep, self.correction, state)
        self.assertLess(targets[self.axis], env.data.ctrl[self.axis])
        env.guardian.authorize(0, state, env._torque(), env._applied, targets)

    def test_unreachable_torque_still_latches_guardian_before_a_write(self):
        env = self.env
        self.select_motion("jump_in_place")
        self.simulate_request(self.limit.torque_nm[1] + 3.)
        old = env.data.ctrl.copy()
        with self.assertRaisesRegex(SafetyTrip, "requested torque outside range: waist_pitch_joint"):
            env.step(correction=self.correction)
        np.testing.assert_array_equal(env.data.ctrl, old)
        self.assertEqual(env.steps, 0)
        self.assertFalse(env.control_status()["actuation_enabled"])

    def test_walking_still_uses_its_original_motion_proposal(self):
        self.select_motion("walk_forward")
        self.simulate_request(self.limit.torque_nm[1] + .5)
        with self.assertRaisesRegex(SafetyTrip, "requested torque outside range: waist_pitch_joint"):
            self.env.step(correction=self.correction)


if __name__ == "__main__":
    unittest.main()
