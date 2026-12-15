import unittest
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

from core.guardian.safety import SafetyTrip
from core.interfaces.spinal_command import command_adapter
from core.locomotion.protocol import MotionCommand, MotionCorrection, SCALE
from core.locomotion.stopping import BRAKE_DECISIONS
from simulation.motion_env import MotionEnv
from simulation.step_stop import approach_request, ready_to_hold, settle_from_step


class StepStopExecutionTests(unittest.TestCase):
    def setUp(self):
        self.env = MotionEnv('step-stop-test')
        self.zero = MotionCorrection.from_array(np.zeros(12))
        self.policy = Mock()
        self.policy.predict.return_value = self.zero

    def start(self, deadline=15000):
        self.env.submit_motion(MotionCommand(action='step_in_place', timeout_steps=deadline, sequence_id=1))

    def test_mid_decision_request_uses_applied_targets_and_native_stop(self):
        gait = Mock()
        gait.predict.return_value = MotionCorrection.from_array(np.full(12, .02))
        approach_request(self.env, gait, 7)
        self.assertEqual(gait.predict.call_count, 1)
        axes = list(self.env.spinal.motion_axes)
        actual = (self.env.data.ctrl[axes] - self.env.model.key_ctrl[self.env.robot.stand_key, axes]) / SCALE
        actions = []
        settle_from_step(self.env, self.policy, lambda e: actions.append(e.spinal.action))
        self.assertEqual(actions, ['settle_from_step'] * 800 + ['stand'] * 200)
        self.assertEqual(self.policy.predict.call_count, BRAKE_DECISIONS)
        for call in self.policy.predict.call_args_list:
            np.testing.assert_allclose(call.args[0].values[:12], actual)
        self.assertEqual(self.env.steps, 1007)
        self.assertEqual(self.env.spinal.action, 'stop')
        self.assertIsNone(self.env.guardian.deadline_step)
        self.env.step()

    def test_only_active_gait_can_begin_braking_and_an_expired_deadline_wins(self):
        command = MotionCommand(action='settle_from_step', timeout_steps=2, sequence_id=2)
        with self.assertRaises(ValidationError):
            command_adapter.validate_python(command.model_dump())
        with self.assertRaisesRegex(ValueError, 'active step_in_place'):
            self.env.submit_motion(command)
        self.start(10)
        self.env.submit_motion(command)
        with self.assertRaises(ValueError):
            self.env.submit_motion(command.model_copy(update={'sequence_id': 3}))
        self.assertEqual(self.env.guardian.deadline_step, 2)
        self.env.step(correction=self.zero)
        self.env.step(correction=self.zero)
        with self.assertRaisesRegex(SafetyTrip, 'timeout'):
            self.env.step(correction=self.zero)
        self.env.reset()
        self.start(1)
        self.env.step(correction=self.zero)
        with self.assertRaisesRegex(SafetyTrip, 'timeout'):
            settle_from_step(self.env, self.policy)
        self.assertFalse(self.env.control_status()['actuation_enabled'])

    def test_inference_errors_latch_protection_before_advancing(self):
        self.start()
        self.policy.predict.side_effect = SafetyTrip('invalid inference')
        with self.assertRaisesRegex(SafetyTrip, 'invalid inference'):
            settle_from_step(self.env, self.policy)
        self.assertFalse(self.env.control_status()['actuation_enabled'])
        self.assertEqual(self.env.steps, 0)
        self.env.reset()
        with self.assertRaisesRegex(SafetyTrip, 'stepping policy failed'):
            approach_request(self.env, self.policy, 9)
        self.assertFalse(self.env.control_status()['actuation_enabled'])

    def test_emergency_stop_preempts_neural_braking(self):
        self.start()
        def interrupt(env):
            if env.steps == 14:
                env.submit(dict(action='emergency_stop', sequence_id=1))
        with self.assertRaises(SafetyTrip):
            settle_from_step(self.env, self.policy, interrupt)
        self.assertEqual(self.env.steps, 14)
        self.assertEqual(self.env.control_status()['action'], 'emergency_stop')
        self.assertFalse(self.env.control_status()['actuation_enabled'])
        with self.assertRaises(SafetyTrip):
            self.env.step()

    def test_handoff_requires_contiguous_settled_feedback(self):
        state = self.env.last_verified_sample.state
        self.assertTrue(ready_to_hold(state))
        self.assertFalse(ready_to_hold(state.model_copy(update={'angular_velocity': (.2, 0., 0.)})))
        feet = state.foot_contact.model_copy(update={'left': False})
        self.assertFalse(ready_to_hold(state.model_copy(update={'foot_contact': feet})))
        self.start()
        # One loss among the final 50 ticks must break the continuous handoff condition.
        with patch('simulation.step_stop.ready_to_hold', side_effect=[True] * 150 + [False] + [True] * 49):
            with self.assertRaisesRegex(SafetyTrip, 'insufficient settled'):
                settle_from_step(self.env, self.policy)
        self.assertEqual(self.env.steps, 1000)
        self.assertFalse(self.env.control_status()['actuation_enabled'])
