import tempfile
import unittest
from pathlib import Path

import numpy as np

from fit import examples
from quasistatic import HERE, Reference, targets
from scripts.distill_phase_demonstrations import load_demonstration


class QuasistaticTeacherTests(unittest.TestCase):
    def test_support_transfer_then_alternating_swing(self):
        gait = Reference(crouch=.016, lift=.022, sway=.12, transfer=.48)
        pelvis, feet = gait.targets(0.)
        np.testing.assert_allclose(pelvis, gait.initial[:3])
        np.testing.assert_allclose(feet, gait.origins)
        for half_cycle, swing in ((0, 1), (1, 0)):
            start = 2. + half_cycle * 6.
            _, planted = gait.targets(start + .3 * 6.)
            np.testing.assert_allclose(planted, gait.origins)
            pelvis, feet = gait.targets(start + .73 * 6.)
            np.testing.assert_allclose(feet[1 - swing], gait.origins[1 - swing])
            np.testing.assert_allclose(feet[swing][:2], gait.origins[swing][:2])
            self.assertGreater(feet[swing][2] - gait.origins[swing][2], .020)
            self.assertAlmostEqual(abs(pelvis[1] - gait.initial[1]), .12)

    def test_distillation_reference_has_no_clipped_frames(self):
        actions, pelvis, clipped = targets(HERE / 'quasistatic/A.npz', 1., .8, 1.)
        self.assertEqual(clipped, 0)
        self.assertTrue(np.isfinite(actions).all())
        self.assertLessEqual(np.abs(actions).max(), 1.)
        with np.load(HERE / 'qs-a/reference.npz') as archive:
            np.testing.assert_array_equal(actions, archive['actions'])
            np.testing.assert_array_equal(pelvis, archive['pelvis'])


class FrictionDistillationTests(unittest.TestCase):
    def test_heldout_trajectory_matches_relabelled_feedback(self):
        sample = HERE / 'qs-a/seed-6101109.npz'
        _, recorded = load_demonstration(sample)
        with np.load(HERE / 'qs-a/reference.npz') as reference:
            inputs, labels = examples([sample], reference['actions'], reference['pelvis'],
                                      np.random.default_rng(41))
        self.assertEqual(len(inputs), 4 * len(recorded))
        np.testing.assert_allclose(labels[:len(recorded)].numpy(), recorded, atol=2e-5, rtol=0)
        self.assertGreater((labels[len(recorded):2 * len(recorded)] - labels[:len(recorded)]).abs().max().item(), .01)

    def test_mismatched_labels_are_rejected_before_training(self):
        raw, labels = load_demonstration(HERE / 'qs-a/seed-6101108.npz')
        labels[0, 0] = -.9 if labels[0, 0] > 0 else .9
        with tempfile.TemporaryDirectory() as tmp, np.load(HERE / 'qs-a/reference.npz') as reference:
            path = Path(tmp) / 'seed.npz'
            np.savez(path, observations=raw, actions=labels)
            with self.assertRaisesRegex(ValueError, 'inconsistent teacher'):
                examples([path], reference['actions'], reference['pelvis'], np.random.default_rng(1))
