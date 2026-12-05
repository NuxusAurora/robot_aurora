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
