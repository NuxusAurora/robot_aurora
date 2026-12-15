import unittest

import numpy as np

from knee_search import TRAIN_SEED, knee_extension, load_parents, measure, rank, retime


class KneeSearchTests(unittest.TestCase):
    def test_extension_requires_bilateral_load_and_excludes_air_and_flexion(self):
        trace = [(step, -9., -9., 80., 80.) for step in range(30)]
        trace += [(step, -7., -7., 80., 0.) for step in range(30, 80)]
        trace += [(step, -2., -1.5, 80., 80.) for step in range(80, 90)]
        trace += [(step, 4., 5., 80., 80.) for step in range(90, 100)]
        trace += [(step, -8., -8., 80., 80.) for step in range(100, 110)]
        self.assertAlmostEqual(knee_extension(trace, 100, .002), 1.5)
        self.assertIsNone(knee_extension(trace, None, .002))

    def test_faster_height_prioritizes_real_jumps_and_measurable_speed_gain(self):
        baseline = dict(confirmed=True, clearance_m=.009, loaded_knee_extension_rad_s=1.)
        faster = dict(confirmed=True, clearance_m=.010, loaded_knee_extension_rad_s=1.04)
        highest = dict(confirmed=True, clearance_m=.020, loaded_knee_extension_rad_s=1.02)
        falling = dict(confirmed=False, clearance_m=.2, max_ground_upward_m_s=.3)
        self.assertGreater(rank(faster, 'faster_height', 1.), rank(baseline, 'faster_height', 1.))
        self.assertGreater(rank(faster, 'faster_height', 1.), rank(highest, 'faster_height', 1.))
        self.assertGreater(rank(highest, 'height', 1.), rank(faster, 'height', 1.))
        self.assertGreater(rank(baseline, 'height', 1.), rank(falling, 'height', 1.))

    def test_retiming_changes_only_the_knee_phase_weights(self):
        parent = load_parents()['height_parent']
        original = parent.copy()
        tuned = retime(parent, .48, .025, .14, .23)
        np.testing.assert_array_equal(parent, original)
        np.testing.assert_array_equal(tuned[[0, 2]], parent[[0, 2]])
        np.testing.assert_array_equal(tuned[1, -4:], parent[1, -4:])
        self.assertFalse(np.array_equal(tuned[1, :-4], parent[1, :-4]))

    def test_guarded_baseline_keeps_its_frozen_jump_and_measures_extension(self):
        row = measure(load_parents()['height_parent'], TRAIN_SEED)
        self.assertTrue(row['confirmed'])
        self.assertEqual(row['ended'], 'foot_touchdown')
        self.assertAlmostEqual(row['clearance_m'], .009114428, places=7)
        self.assertGreater(row['loaded_knee_extension_rad_s'], .5)


if __name__ == '__main__':
    unittest.main()
