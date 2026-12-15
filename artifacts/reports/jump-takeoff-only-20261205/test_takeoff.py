import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate import JumpActor, rollout
from search import PARENT_SHA, PREVIOUS, flight_score, perturb


class TakeoffExperimentTests(unittest.TestCase):
    def test_frozen_parent_has_a_confirmed_body_unsupported_flight(self):
        parent = JumpActor.load(PREVIOUS/'actor.npy', PARENT_SHA)
        result = rollout(parent, 875191)
        self.assertTrue(result['confirmed'])
        self.assertGreaterEqual(result['air_ms'], 20.)
        self.assertGreater(result['takeoff_vz_m_s'], 0.)
        self.assertGreater(result['clearance_m'], .005)
        self.assertIsNone(result['first_body_contact'])

    def test_body_contact_before_takeoff_excludes_the_later_rising_feet(self):
        parent = JumpActor.load(PREVIOUS/'actor.npy', PARENT_SHA)
        with patch('evaluate.has_body_ground_support', side_effect=lambda env, _: env.steps >= 700):
            result = rollout(parent, 875191)
        self.assertFalse(result['confirmed'])
        self.assertEqual(result['first_body_contact'], 700)
        self.assertEqual(result['ended'], 'body_contact')
        self.assertEqual(result['clearance_m'], 0.)

    def test_a_landing_or_guardian_veto_after_flight_does_not_change_takeoff_score(self):
        flight = dict(confirmed=True, clearance_m=.05, com_rise_m=.025, takeoff_vz_m_s=.7)
        for branch in ('height', 'thrust', 'coupled'):
            with self.subTest(branch=branch):
                self.assertEqual(flight_score(flight | {'ended': 'foot_touchdown'}, branch),
                                 flight_score(flight | {'ended': 'guardian'}, branch))
                ground = dict(confirmed=False, clearance_m=.5, max_ground_upward_m_s=6.)
                self.assertGreater(flight_score(flight, branch), flight_score(ground, branch))

    def test_descending_candidate_with_high_clearance_loses_to_upward_takeoff(self):
        first_search = Path(__file__).resolve().parent / 'first-search'
        falling = JumpActor.load(first_search/'height.npy',
                                 'c927fa56d50cf4e362b85802b565f582d4eb085f1275243ba69b75d43f5f1c44')
        falling_row = rollout(falling, 875191)
        genuine_row = rollout(JumpActor.load(PREVIOUS/'actor.npy', PARENT_SHA), 875191)
        raw = falling_row['highest_raw_flight']
        self.assertGreater(raw['clearance_m'], .06)
        self.assertLess(raw['takeoff_vz_m_s'], 0.)
        self.assertEqual(raw['com_rise_m'], 0.)
        self.assertFalse(falling_row['confirmed'])
        self.assertEqual(falling_row['clearance_m'], 0.)
        for branch in ('height', 'thrust', 'coupled'):
            with self.subTest(branch=branch):
                self.assertGreater(flight_score(genuine_row, branch), flight_score(falling_row, branch))

    def test_parameter_perturbations_preserve_the_parent_and_reproduce_by_seed(self):
        parent = JumpActor.load(PREVIOUS/'actor.npy', PARENT_SHA).weights
        snapshot = parent.copy()
        one = perturb(parent, np.random.default_rng(26), .12, 'thrust')
        two = perturb(parent, np.random.default_rng(26), .12, 'thrust')
        np.testing.assert_array_equal(parent, snapshot)
        np.testing.assert_array_equal(one, two)
        self.assertEqual(one.shape, parent.shape)
        self.assertTrue(np.isfinite(one).all())


if __name__ == '__main__':
    unittest.main()
