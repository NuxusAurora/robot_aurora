import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import long_hold
import probe


class DiagnosticTests(unittest.TestCase):
    def test_development_interpolation_bounds_and_real_fixed_hold(self):
        np.testing.assert_allclose(probe.smooth(np.array([-.1, 0., .5, 1., 1.1])), [0., 0., .5, 1., 1.])
        row = probe.trial((7100001, .24, .4, 'fade'))
        self.assertIsNone(row['failure'])
        self.assertEqual(row['steps'], 2120)
        self.assertEqual(row['stages'], ['gait', 'return', 'stand', 'stop'])
        self.assertTrue(all(row['trace'][-1]['contact']))

    def test_long_native_hold_counts_full_quiet_interval_and_rejects_interruption(self):
        frozen = json.loads((long_hold.HERE/'frozen.json').read_text())
        gait, stop = (Path(frozen[k]) for k in ('gait', 'stop_actor'))
        paths = (long_hold.ROOT/gait, long_hold.ROOT/stop, frozen['sha256'][str(gait)])
        row = long_hold.trial((.4, 7102010, .24), *paths)
        self.assertTrue(row['passed'], row)
        self.assertEqual(row['double_support_ticks'], 15000)
        self.assertEqual(row['quiet_window_s'], 29.)
        with patch.object(long_hold, 'settle_from_step', side_effect=long_hold.SafetyTrip('interrupted')):
            row = long_hold.trial((.4, 7102010, .24), *paths)
        self.assertFalse(row['passed'])
        self.assertEqual(row['hold_ticks'], 0)
