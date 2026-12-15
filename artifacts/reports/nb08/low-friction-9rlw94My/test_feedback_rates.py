import unittest

import numpy as np

from feedback_rates import rate_labels, offline_labels
from core.locomotion.protocol import SCALE


class RateLabelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 125))
        self.x[:, 0] = 1.
        self.x[:, 5] = .1
        self.x[:, 7] = .1
        self.x[:, 111], self.x[:, 114] = .12, -.12
        self.frames = np.arange(2)
        self.actions = np.zeros((3, 12))
        self.pelvis = np.zeros((3, 3))
        self.pelvis[:, 0] = [0., .001, .002]

    def test_unit_gains_reproduce_original_labels_without_touching_observations(self):
        before = self.x.copy()
        args = (self.x, self.frames, self.actions, self.pelvis)
        np.testing.assert_allclose(rate_labels(*args, linear=1., pitch=1.), offline_labels(*args))
        np.testing.assert_array_equal(self.x, before)

    def test_zero_gains_remove_only_velocity_error_and_pitch_rate(self):
        args = (self.x, self.frames, self.actions, self.pelvis)
        difference = (rate_labels(*args, linear=0., pitch=0.) - offline_labels(*args)) * SCALE
        expected = np.zeros_like(difference)
        expected[:, [0, 6]] = .25 * (.1 - .001 / .02)
        expected[:, [4, 10]] = -.25 * (.1 - .001 / .02) - .1 * .1
        np.testing.assert_allclose(difference, expected, atol=1e-8)
