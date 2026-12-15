import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import mujoco
import numpy as np
from pydantic import ValidationError

from core.guardian.safety import SafetyTrip
from simulation.mujoco_env import ACTUATION, MujocoEnv
from simulation.robot import G1Robot, SIMULATION_LIMITS
from tests.safety.fixtures import stand, stop


class GuardedG1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = MujocoEnv("safety-test")

    def setUp(self):
        self.env.reset()

    def assert_disarmed(self, step):
        env = self.env
        self.assertEqual(env.steps, step)
        self.assertEqual(env.spinal.action, "emergency_stop")
        self.assertTrue(env.model.opt.disableflags & ACTUATION)
        np.testing.assert_array_equal(env.data.actuator_force, 0.)
        np.testing.assert_array_equal(env.data.qfrc_actuator, 0.)
        with self.assertRaises(SafetyTrip):
            env.step()
        with self.assertRaises(SafetyTrip):
            env.submit(stand(200, 100))
        self.assertEqual(env.steps, step)

    def test_model_supplies_limits_and_expected_servo_torques_for_all_axes(self):
        e = self.env
        m, d = e.model, e.data
        published = json.loads(SIMULATION_LIMITS.read_text())["joints"]
        self.assertEqual(set(published), {limit.name for limit in e.robot.limits})
        d.qvel[e.robot.dof_indices] = np.linspace(-.05, .05, m.nu)
        d.ctrl[:] += .001
        mujoco.mj_forward(m, d)
        for axis, limit in enumerate(e.robot.limits):
            with self.subTest(joint=limit.name):
                joint = m.joint(limit.name)
                reference = published[limit.name]
                self.assertEqual(limit.velocity_rad_s, reference["velocity_rad_s"])
                self.assertEqual(limit.torque_nm, (-reference["effort_nm"], reference["effort_nm"]))
                expected_position = (max(reference["position_rad"][0], joint.range[0]),
                                     min(reference["position_rad"][1], joint.range[1]))
                self.assertEqual(limit.position_rad, expected_position)
                np.testing.assert_array_equal(limit.torque_nm, m.actuator_forcerange[axis])
                lo, hi = m.actuator_ctrlrange[axis]
                self.assertEqual(limit.target_rad, (max(lo, expected_position[0]), min(hi, expected_position[1])))
                q, v = d.joint(limit.name).qpos[0], d.joint(limit.name).qvel[0]
                self.assertAlmostEqual(limit.stiffness * (d.ctrl[axis] - q) - limit.damping * v,
                                       d.actuator_force[axis])
        m.actuator_forcelimited[0] = False
        try:
            with self.assertRaisesRegex(ValueError, "limited unit-gear"):
                G1Robot(m)
        finally:
            m.actuator_forcelimited[0] = True

    def test_ankle_uses_official_effort_bound_in_guardian_and_engine(self):
        e = self.env
        axis = e.model.actuator("left_ankle_pitch_joint").id
        limit = e.robot.limits[axis]
        self.assertEqual((limit.velocity_rad_s, limit.torque_nm), (37., (-50., 50.)))
        q = e.robot.qpos_indices[axis]
        e.data.qpos[q] += .08
        mujoco.mj_forward(e.model, e.data)
        self.assertAlmostEqual(e.data.actuator_force[axis], -40.)
        e.step()
        self.assertEqual(e.steps, 1)
        self.assertIsNone(e.guardian.stop_reason)

        e.reset()
        e.data.qpos[q] += .11
        mujoco.mj_forward(e.model, e.data)
        self.assertAlmostEqual(e.data.actuator_force[axis], -50.)
        with self.assertRaisesRegex(SafetyTrip, "requested torque outside range: left_ankle_pitch_joint"):
            e.step()
        self.assert_disarmed(0)

    def test_stop_captures_pose_then_stand_restores_the_keyframe(self):
        e = self.env
        key = e.data.ctrl.copy()
        e.submit(stand(1, 100))
        for _ in range(50):
            e.step()
        capture = e.data.qpos[e.robot.qpos_indices].copy()
        self.assertGreater(np.max(np.abs(capture - key)), .0001)
        e.submit(stop(2))
        for _ in range(60):
            e.step()
        self.assertIsNone(e.guardian.deadline_step)
        np.testing.assert_array_equal(e.data.ctrl, capture)
        e.submit(stand(3, 20))
        for _ in range(10):
            e.step()
        np.testing.assert_array_equal(e.data.ctrl, key)

    def test_rejected_commands_do_not_refresh_deadline_and_clear_nothing(self):
        e = self.env
        e.submit(stand(5, 2))
        e.step()
        status = e.control_status()
        for bad in (stop(4), stand(5, 100), stand(6, 15_001), stop(6) | {"action": "walk"}):
            with self.subTest(command=bad), self.assertRaises(ValueError):
                e.submit(bad)
            self.assertEqual(e.control_status(), status)
        e.step()
        t = e.data.time
        with self.assertRaisesRegex(SafetyTrip, "timeout at step 2"):
            e.submit(stand(6, 100))
        self.assert_disarmed(2)
        self.assertEqual(e.data.time, t)

    def test_emergency_stop_preempts_replay_and_only_reset_rearms(self):
        e = self.env
        e.submit(stand(5, 20))
        e.step()
        pose = e.data.qpos.copy()
        e.submit(stop(1, emergency=True))
        e.submit(stop(1, emergency=True))
        self.assertEqual(e.spinal.sequence_id, 5)
        self.assert_disarmed(1)
        np.testing.assert_array_equal(e.data.qpos, pose)
        with self.assertRaises(ValueError):
            e.reset(float("nan"))
        with self.assertRaises(ValidationError):
            e.submit({"action": "reset", "sequence_id": 6})
        self.assert_disarmed(1)
        e.reset()
        e.submit(stand(1, 1))
        e.step()
        self.assertTrue(e.control_status()["actuation_enabled"])

    def test_independent_veto_precedes_write_and_integration_for_faulty_spinal_output(self):
        e = self.env
        for wrong, reason in ((float("nan"), "target"), (3., "target"), (.003, "rate")):
            with self.subTest(wrong=wrong):
                e.reset()
                before_ctrl, before_pose = e.data.ctrl.copy(), e.data.qpos.copy()
                faulty = before_ctrl.copy()
                faulty[0] = wrong
                with patch.object(e.spinal, "propose", return_value=tuple(faulty)):
                    with self.assertRaisesRegex(SafetyTrip, reason):
                        e.step()
                self.assert_disarmed(0)
                np.testing.assert_array_equal(e.data.ctrl, before_ctrl)
                np.testing.assert_array_equal(e.data.qpos, before_pose)

    def test_sensor_faults_torque_and_external_writes_stop_before_next_step(self):
        e = self.env
        q, v = e.robot.qpos_indices[0], e.robot.dof_indices[0]
        wrist = e.model.actuator("left_wrist_yaw_joint").id
        for field, index, value, reason in (
            ("qpos", q, 3.0, "joint position"), ("qvel", v, 32.1, "joint velocity"),
            ("ctrl", 0, .001, "outside the fixed"), ("qacc", 0, float("inf"), "nonfinite"),
            ("sensordata", 0, float("nan"), "nonfinite"), ("actuator_force", wrist, 5.1, "measured torque"),
            ("qpos", e.robot.qpos_indices[wrist], .02, "requested torque"),
        ):
            with self.subTest(field=field, reason=reason):
                e.reset()
                getattr(e.data, field)[index] = value
                with self.assertRaisesRegex(SafetyTrip, reason):
                    e.step()
                self.assert_disarmed(0)

    def test_post_step_fault_latches_before_returning_to_caller(self):
        e = self.env
        original = mujoco.mj_forward

        def corrupt_feedback(model, data):
            original(model, data)
            data.qvel[e.robot.dof_indices[0]] = 32.1

        with patch("simulation.mujoco_env.mujoco.mj_forward", side_effect=corrupt_feedback):
            with self.assertRaisesRegex(SafetyTrip, "joint velocity"):
                e.step()
        self.assert_disarmed(1)
        self.assertEqual(e.last_verified_sample.step, 0)

    def test_clock_and_disabled_engine_limits_are_checked_before_integration(self):
        e = self.env
        e.data.time = float("nan")
        with self.assertRaisesRegex(SafetyTrip, "physics time"):
            e.step()
        self.assert_disarmed(0)
        e.reset()
        flag = int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
        e.model.opt.disableflags |= flag
        try:
            with self.assertRaisesRegex(SafetyTrip, "limits or timestep"):
                e.step()
            self.assert_disarmed(0)
            with self.assertRaises(SafetyTrip):
                e.reset()
            self.assert_disarmed(0)
        finally:
            e.model.opt.disableflags &= ~flag

    def test_concurrent_stop_and_step_leave_actuation_disabled(self):
        e = self.env
        in_step, release, stop_started = Event(), Event(), Event()
        propose = e.spinal.propose

        def delayed_proposal(*args):
            in_step.set()
            self.assertTrue(release.wait(3))
            return propose(*args)

        def request_stop():
            stop_started.set()
            e.submit(stop(1, emergency=True))

        with patch.object(e.spinal, "propose", side_effect=delayed_proposal), ThreadPoolExecutor(2) as pool:
            tick = pool.submit(e.step)
            self.assertTrue(in_step.wait(3))
            halt = pool.submit(request_stop)
            self.assertTrue(stop_started.wait(3))
            release.set()
            tick.result(timeout=3)
            halt.result(timeout=3)
        self.assert_disarmed(1)
