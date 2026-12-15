from pathlib import Path
import unittest

import numpy as np

from measure_launch import measure
from search import HOLDOUT, PhaseJumpActor, REPORTS, SOURCES, counter_movement, perturb, score, trial_weights


class VerticalLaunchTests(unittest.TestCase):
    def test_zero_weights_do_not_rank_as_a_confirmed_flight(self):
        stationary = trial_weights(np.zeros(PhaseJumpActor.SHAPE))
        launched = stationary | dict(confirmed=True, clearance_m=.001, com_rise_m=.001, takeoff_vz_m_s=.15)
        self.assertFalse(stationary["confirmed"])
        self.assertGreater(score(launched, "sole"), score(stationary, "sole"))
        self.assertGreater(score(launched, "impulse"), score(stationary, "impulse"))

    def test_reference_and_mutation_are_finite_and_keep_the_parent_intact(self):
        rng = np.random.default_rng(504241)
        weights = counter_movement(rng)
        before = weights.copy()
        for focus in range(3):
            mutation = perturb(weights, {"takeoff_step": None}, rng, .07, focus)
            self.assertIsInstance(PhaseJumpActor(mutation), PhaseJumpActor)
            self.assertFalse(np.array_equal(mutation, weights))
        np.testing.assert_array_equal(weights, before)

    def test_loaded_launch_telemetry_respects_current_target_and_torque_limits(self):
        result = measure(Path(REPORTS / SOURCES[0]), HOLDOUT[0])
        self.assertTrue(result["flight"]["confirmed"])
        self.assertGreater(result["loaded_launch"]["loaded_frames"], 0)
        for joint in result["loaded_launch"]["joints"].values():
            self.assertLessEqual(joint["peak_target_slew_rad_s"], 1. + 1e-10)
            self.assertLessEqual(joint["peak_measured_torque_fraction"], 1. + 1e-10)


if __name__ == "__main__":
    unittest.main()
