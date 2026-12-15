import unittest

from core.guardian.safety import SafetyTrip
from margin_probe import SpeedObserver, TerrainSpec, ranking


class MarginProbeTests(unittest.TestCase):
    def test_observer_includes_velocity_at_a_guardian_veto(self):
        env = SpeedObserver('speed-probe-test', TerrainSpec(friction=.4))
        joint = 'left_ankle_pitch_joint'
        axis = next(i for i, record in enumerate(env.robot.joints) if record['name'] == joint)
        env.data.qvel[env.robot.dof_indices[axis]] = -2.1
        with self.assertRaises(SafetyTrip):
            env.step()
        self.assertEqual(env.peak_joint, joint)
        self.assertEqual(env.peak_speed, 2.1)
        self.assertFalse(env.control_status()['actuation_enabled'])
        env.reset()
        self.assertEqual(env.peak_speed, 0.)

    def test_ranking_prioritizes_passes_then_speed_then_swing_height(self):
        row = dict(passed=True, peak_speed_rad_s=1.7, peaks_mm=[12., 13., 19., 14.])
        self.assertGreater(ranking([row]), ranking([dict(row, passed=False, peak_speed_rad_s=.1)]))
        self.assertGreater(ranking([row]), ranking([dict(row, peak_speed_rad_s=1.8, peaks_mm=[25.] * 4)]))
        self.assertGreater(ranking([row]), ranking([dict(row, peaks_mm=[14., 1., 16., 17.])]))
