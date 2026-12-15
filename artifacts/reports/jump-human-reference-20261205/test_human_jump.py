import unittest

import numpy as np

from human_jump import PARENT, PARENT_SHA, TRAIN, JumpActor, extract_capture, fit, rank, replay
from release_search import perturb, score


class HumanJumpTests(unittest.TestCase):
    def test_capture_has_measured_crouch_and_subsequent_foot_clearance(self):
        capture = extract_capture()
        marks = capture.landmarks
        np.testing.assert_allclose(np.diff(capture.time), .01)
        self.assertEqual(capture.offsets_rad.shape, (301, 3))
        self.assertTrue(np.isfinite(capture.offsets_rad).all())
        self.assertLess(marks['crouch_s'], marks['toe_off_proxy_s'])
        self.assertLess(marks['toe_off_proxy_s'], marks['touchdown_proxy_s'])
        self.assertGreater(marks['crouch_depth_m'], .25)
        self.assertGreater(marks['peak_pelvis_rise_after_toe_off_m'], .15)

    def test_fit_mirrors_neural_actions_and_preserves_parent_weights(self):
        person = extract_capture()
        parent = JumpActor.load(PARENT, PARENT_SHA).weights
        saved = parent.copy()
        settings = np.array([.1, .56, .31, .45, .46, .43, -.015, 0., .03, .05, 0.])
        weights = fit(person, parent, settings)
        actor = JumpActor.from_weights(weights)
        state = type('Standing', (), dict(linear_velocity=(0.,)*3, orientation=(1., 0., 0., 0.),
                                         angular_velocity=(0.,)*3))()
        action = actor.predict(.35, state).unit
        self.assertEqual(action[:6], action[6:])
        self.assertGreater(action[3], .3)
        np.testing.assert_array_equal(parent, saved)
        np.testing.assert_array_equal(weights[:, -4:], 0.)

    def test_body_unsupported_but_descending_flight_cannot_win(self):
        falling = dict(confirmed=False, clearance_m=.25, max_ground_upward_m_s=.9, verified_steps=890)
        takeoff = dict(confirmed=True, clearance_m=.003, takeoff_vz_m_s=.2)
        for group in ('human_height', 'human_thrust', 'hybrid_height', 'hybrid_thrust'):
            self.assertGreater(rank(takeoff, group), rank(falling, group))

    def test_frozen_parent_replays_through_existing_guardian(self):
        actor = JumpActor.load(PARENT, PARENT_SHA)
        results = replay(actor.weights, TRAIN)
        self.assertTrue(results['confirmed'])
        self.assertEqual(results['ended'], 'foot_touchdown')
        self.assertGreater(results['clearance_m'], .009)

    def test_push_off_refinement_retains_early_preparation_and_is_reproducible(self):
        parent = JumpActor.load(PARENT, PARENT_SHA).weights
        saved = parent.copy()
        a = perturb(parent, .48, np.random.default_rng(12), .09, 'height')
        b = perturb(parent, .48, np.random.default_rng(12), .09, 'height')
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(parent, saved)
        np.testing.assert_allclose(a[:, :8], parent[:, :8], atol=1e-7)
        self.assertGreater(np.max(np.abs(a[:, 40:56] - parent[:, 40:56])), .01)

    def test_push_off_objective_requires_upward_takeoff(self):
        falling = dict(confirmed=False, clearance_m=.20, max_ground_upward_m_s=.95)
        good = dict(confirmed=True, clearance_m=.01, com_rise_m=.003)
        for goal in ('height', 'push_off'):
            self.assertGreater(score(good, goal), score(falling, goal))


if __name__ == '__main__':
    unittest.main()
