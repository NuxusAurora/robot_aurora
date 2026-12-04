import math
import unittest

import mujoco
import numpy as np

from simulation.mujoco_env import MujocoEnv


class SensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = MujocoEnv("sensor-test")

    def test_left_right_both_and_neither_are_distinguishable(self):
        for lift, roll, expected in [(0, 0, (True, True)), (0.1, 0, (False, False)),
                                     (0, 0.13, (False, True)), (0, -0.13, (True, False))]:
            with self.subTest(lift=lift, roll=roll):
                e = self.env
                e.reset(lift)
                start = e.robot.base_qpos + 3
                e.data.qpos[start:start+4] = [math.cos(roll/2), math.sin(roll/2), 0, 0]
                mujoco.mj_forward(e.model, e.data)
                sample = e.sample()
                feet, loads = sample.state.foot_contact, sample.foot_normal_force_n
                self.assertEqual((feet.left, feet.right), expected)
                for loaded, force in zip(expected, (loads.left, loads.right)):
                    if loaded:
                        self.assertGreater(force, 1.0)
                    else:
                        self.assertEqual(force, 0.0)

    def test_joint_mapping_pose_world_twist_and_local_imu(self):
        e = self.env
        e.reset(0.30)
        d, m = e.data, e.model
        q = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
        d.qpos[3:7] = q
        d.qvel[:6] = [0.4, -0.2, 0.1, 1, 0, 0]
        j = m.joint("right_elbow_joint").id
        d.qpos[m.jnt_qposadr[j]] = 0.6
        d.qvel[m.jnt_dofadr[j]] = 0.25
        mujoco.mj_forward(m, d)
        sample = e.sample()
        state = sample.state
        k = [item["name"] for item in e.robot.joints].index("right_elbow_joint")
        self.assertAlmostEqual(state.joint_position[k], 0.6)
        self.assertAlmostEqual(state.joint_velocity[k], 0.25)
        self.assertAlmostEqual(state.base_height, 1.09)
        np.testing.assert_allclose(state.orientation, q)
        np.testing.assert_allclose(state.terrain_normal, [0, 0, 1])
        np.testing.assert_allclose(state.linear_velocity, [0.4, -0.2, 0.1], atol=1e-10)
        np.testing.assert_allclose(state.angular_velocity, [0, 1, 0], atol=1e-10)
        np.testing.assert_allclose(sample.pelvis_imu.angular_velocity, [1, 0, 0], atol=1e-10)
        for site, imu in (("pelvis", sample.pelvis_imu), ("torso", sample.torso_imu)):
            for suffix, recorded in (("angular-velocity", imu.angular_velocity),
                                     ("linear-acceleration", imu.acceleration)):
                address = m.sensor_adr[m.sensor(f"imu-{site}-{suffix}").id]
                np.testing.assert_array_equal(recorded, d.sensordata[address:address + 3])

    def test_settled_normal_forces_support_robot_weight(self):
        e = self.env
        e.reset()
        for _ in range(250):
            e.step()
        loads = e.sample().foot_normal_force_n
        weight = e.model.body_mass.sum() * abs(e.model.opt.gravity[2])
        self.assertAlmostEqual((loads.left + loads.right) / weight, 1.0, delta=0.01)
