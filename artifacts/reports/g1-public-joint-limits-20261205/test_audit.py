from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audit import compare_samples, load_reference


class OfficialLimitAuditTests(unittest.TestCase):
    def test_wrong_urdf_digest_is_rejected(self):
        with TemporaryDirectory() as temp:
            candidate = Path(temp) / 'wrong.urdf'
            candidate.write_text('<robot/>')
            with self.assertRaisesRegex(ValueError, 'pinned source'):
                load_reference(candidate)

    def test_signed_values_and_separate_joint_limits(self):
        bounds = [dict(position_rad=[-1, 2], velocity_rad_s=20, effort_nm=139),
                  dict(position_rad=[-2, 1], velocity_rad_s=30, effort_nm=35)]
        status = compare_samples(
            np.array([[-1, 1], [-1.01, 0], [0, 0]]),
            np.array([[-20, 30], [-20.01, -30.1], [0, 0]]),
            np.array([[-139, 35], [0, -35.1], [0, 0]]),
            bounds,
        )
        self.assertEqual(status['exceeding_position_samples'], [1, 0])
        self.assertEqual(status['exceeding_velocity_samples'], [1, 1])
        self.assertEqual(status['exceeding_effort_samples'], [0, 1])
        self.assertEqual(status['exceeding_frames'], 1)


if __name__ == '__main__':
    unittest.main()
