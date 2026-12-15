import unittest

import numpy as np
import torch

from core.locomotion.phase_policy import PhaseActor
from scripts.distill_phase_demonstrations import load_demonstration
from scripts.train_counterfactual_phase import INPUTS, ROOT, normalized_net, offline_labels, raw_actor


class CounterfactualPhaseTests(unittest.TestCase):
    def test_replays_every_joint_of_heldout_physical_trajectory(self):
        directory = ROOT / 'artifacts/reports/nb08'
        obs, expected = load_demonstration(directory / 'teacher-demonstrations-v1/seed-1007.npz')
        with np.load(directory / 'reference_shallow_crouch.npz') as reference:
            actual = offline_labels(obs, np.arange(len(obs)), reference['actions'], reference['pelvis'])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)

    def test_inference_matches_training_before_and_after_updates(self):
        torch.manual_seed(192)
        actor = PhaseActor()
        x = torch.randn(32, actor.net[0].in_features)
        center = torch.randn(len(INPUTS))
        scale = torch.linspace(.02, 1.5, len(INPUTS))
        inactive = sorted(set(range(x.shape[1])).difference(INPUTS))
        with torch.no_grad():
            actor.net[0].weight[:, inactive] = 0
            fit = normalized_net(actor, center, scale)
            normalized = (x[:, INPUTS] - center) / scale
            torch.testing.assert_close(fit(normalized), actor.net(x), atol=1e-5, rtol=1e-5)
            fit[0].weight.add_(.015)
            fit[4].bias.sub_(.01)
            restored = raw_actor(fit, center, scale)
            torch.testing.assert_close(restored.net(x), fit(normalized), atol=1e-5, rtol=1e-5)
            self.assertEqual(torch.count_nonzero(restored.net[0].weight[:, inactive]).item(), 0)

    def test_rejects_parent_that_uses_other_feedback(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            normalized_net(PhaseActor(), torch.zeros(len(INPUTS)), torch.ones(len(INPUTS)))


if __name__ == '__main__':
    unittest.main()
