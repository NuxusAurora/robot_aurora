import unittest
import numpy as np
from evolution.experiments.gait_reference import GaitReference

class ReferenceTests(unittest.TestCase):
    def test_offline_reference_is_bounded_and_reproducible(self):
        first=GaitReference(period=12.,stride=0.,clearance=.03,sway=.08)
        second=GaitReference(period=12.,stride=0.,clearance=.03,sway=.08)
        for time in (0.,1.,3.,5.,9.,12.):
            a,b=first.action(time),second.action(time)
            np.testing.assert_allclose(a,b)
            self.assertTrue(np.isfinite(a).all())
            self.assertLessEqual(np.max(np.abs(a)),1)
            self.assertGreaterEqual(min(a[3],a[9]),0)
