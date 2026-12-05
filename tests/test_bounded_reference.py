import unittest
import numpy as np
from evolution.experiments.bounded_reference import BoundedGaitReference

class BoundedReferenceTests(unittest.TestCase):
    def test_clipped_legacy_lift_is_rejected(self):
        ref = BoundedGaitReference(crouch=.025,period=12.,stride=0.,clearance=.06,
                                   sway=.12,transfer=.6,swing_start=.65,swing_duration=.3)
        with self.assertRaisesRegex(ValueError,'exceeds motion action envelope'):
            ref.action(6.8)

    def test_shallow_crouch_lift_fits_envelope(self):
        ref = BoundedGaitReference(crouch=.01,period=12.,stride=0.,clearance=.045,
                                   sway=.12,transfer=.6,swing_start=.65,swing_duration=.3)
        for time in (0.,2.,5.,6.8,8.,12.8,14.,18.8):
            action = ref.action(time)
            self.assertTrue(np.isfinite(action).all())
            self.assertLessEqual(float(abs(action).max()),1.)
        with self.assertRaises(ValueError):BoundedGaitReference(crouch=float('nan'))
