import unittest
import numpy as np
from evolution.training.support_env import SupportTrainingEnv

class SupportTrainingTests(unittest.TestCase):
    def test_support_target_uses_measured_feet_without_mutating_reference(self):
        env=SupportTrainingEnv(horizon=2)
        env.reset(seed=42)
        saved=env.reference['pelvis'].copy()
        left=env.physics.model.body('left_ankle_roll_link').id
        right=env.physics.model.body('right_ankle_roll_link').id
        env.physics.data.xpos[left,1]=.2
        env.physics.data.xpos[right,1]=-.1
        _,pelvis,_=env.target(6.)
        expected=.05+.85*saved[300,1]/.12*.3/2
        self.assertAlmostEqual(pelvis[1],expected)
        np.testing.assert_array_equal(saved,env.reference['pelvis'])
        env.reset(seed=42)
        env.step(np.zeros(12))
        _,_,terminated,truncated,info=env.step(np.zeros(12))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['steps'],20)

    def test_reward_scaling_preserves_physics_and_termination(self):
        from scripts.train_support_normalized import make_env
        from evolution.training.motion_env import REFERENCE
        raw=SupportTrainingEnv(reference=REFERENCE,horizon=1500)
        scaled=make_env(REFERENCE)
        try:
            a,_=raw.reset(seed=87);b,_=scaled.reset(seed=87)
            np.testing.assert_array_equal(a,b)
            out_raw=raw.step(np.zeros(12));out_scaled=scaled.step(np.zeros(12))
            np.testing.assert_array_equal(out_raw[0],out_scaled[0])
            self.assertAlmostEqual(out_scaled[1],out_raw[1]*.01)
            self.assertEqual(out_scaled[2:4],out_raw[2:4])
            self.assertEqual(out_scaled[4]['steps'],out_raw[4]['steps'])
        finally:
            raw.close();scaled.close()
