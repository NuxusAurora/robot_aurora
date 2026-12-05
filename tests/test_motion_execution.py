import unittest
import numpy as np
from pydantic import ValidationError
from core.locomotion.protocol import MotionCommand,MotionCorrection
from simulation.motion_env import MotionEnv
from core.guardian.safety import SafetyTrip

class MotionExecutionTests(unittest.TestCase):
    def test_motion_name_watchdog_and_legacy_stop(self):
        env=MotionEnv('motion')
        env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=10,sequence_id=1))
        self.assertEqual(env.control_status()['action'],'step_in_place')
        self.assertEqual(env.guardian.deadline_step,10)
        for _ in range(10):env.step(correction=MotionCorrection.from_array(np.zeros(12)))
        with self.assertRaises(SafetyTrip):env.step(correction=MotionCorrection.from_array(np.zeros(12)))
        self.assertFalse(env.control_status()['actuation_enabled'])
        env.reset()
        env.submit_motion(MotionCommand(action='turn_left',timeout_steps=100,sequence_id=1))
        env.submit({'action':'stop','sequence_id':2})
        env.step()
        self.assertEqual(env.control_status()['action'],'stop')

    def test_missing_correction_and_invalid_actions_fail_closed(self):
        env=MotionEnv('motion')
        env.submit_motion(MotionCommand(action='walk_forward',timeout_steps=100,sequence_id=1))
        with self.assertRaises(SafetyTrip):env.step()
        for a in (np.ones(12)*2,np.zeros(11),np.full(12,np.nan)):
            with self.assertRaises(ValueError):MotionCorrection.from_array(a)
        with self.assertRaises(ValidationError):
            MotionCorrection(unit=tuple([2.]*12))

    def test_rate_limits_and_emergency_latch(self):
        env=MotionEnv('motion')
        env.submit_motion(MotionCommand(action='walk_backward',timeout_steps=100,sequence_id=1))
        before=env.data.ctrl.copy()
        env.step(correction=MotionCorrection.from_array(np.ones(12)*.2))
        self.assertLessEqual(np.max(np.abs(env.data.ctrl-before)),.002+1e-12)
        env.submit({'action':'emergency_stop','sequence_id':2})
        with self.assertRaises(SafetyTrip):
            env.submit_motion(MotionCommand(action='turn_right',timeout_steps=100,sequence_id=3))
