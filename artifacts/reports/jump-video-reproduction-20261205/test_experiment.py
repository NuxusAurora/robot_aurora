import unittest

import numpy as np

from fit import BASELINE, BASELINE_HASH, TRAINING_SEED, structured_weights, teacher
from measure import END, QUALIFICATION_SEEDS, START, TRACE_COLUMNS, JumpActor, contact_runs, failures, measure


class VideoJumpExperimentTests(unittest.TestCase):
    def test_teacher_and_zero_blend_are_finite_neural_weights(self):
        parent = JumpActor.load(BASELINE, BASELINE_HASH).weights
        np.testing.assert_array_equal(structured_weights(parent, np.zeros(14)), parent)
        actor = JumpActor.from_weights(teacher())
        self.assertEqual(actor.weights.shape, (3, 104))
        self.assertTrue(np.isfinite(actor.weights).all())

    def test_requires_both_feet_airborne_for_twenty_ms(self):
        rows = np.zeros((40, len(TRACE_COLUMNS)))
        rows[:, 0] = np.arange(START + 1, START + 41)
        rows[:, 5:7] = 1
        rows[:, 7] = .01
        rows[1:10, 5:7] = 0
        rows[14:26, 5] = 0
        rows[28:38, 5:7] = 0
        self.assertEqual([segment.tolist() for segment in contact_runs(rows)], [list(range(28, 38))])

    def test_protected_reference_stops_before_liftoff(self):
        direct = JumpActor.from_weights(teacher())
        result = measure(direct, TRAINING_SEED, platforms=True)
        self.assertEqual(result['flights'], 0)
        self.assertLess(result['verified_steps'], END)
        self.assertIn('outside range', result['trip_reason'])
        self.assertFalse(result['both_feet_beyond_destination_edge'])

    def test_original_model_stays_on_the_departure_deck(self):
        baseline = JumpActor.load(BASELINE, BASELINE_HASH)
        row = measure(baseline, TRAINING_SEED, platforms=True)
        self.assertEqual(row['verified_steps'], END)
        self.assertEqual(row['flights'], 1)
        self.assertEqual(row['quiet_stop_s'], 2)
        self.assertLess(min(row['feet_forward_at_touch_m']), 0)
        self.assertIn('destination_platform_not_reached', failures(row, platforms=True))

    def test_rejects_platform_miss_even_when_reported_displacement_is_large(self):
        plausible = dict(trip_reason=None, verified_steps=END, initial_quiet=True, flights=1,
                         feet_forward_at_touch_m=[1.43, 1.42], corrective_step=False, quiet_stop_s=2.,
                         both_feet_beyond_destination_edge=False)
        self.assertEqual(failures(plausible, platforms=True), ['destination_platform_not_reached'])
        self.assertNotIn(TRAINING_SEED, QUALIFICATION_SEEDS)


if __name__ == '__main__':
    unittest.main()
