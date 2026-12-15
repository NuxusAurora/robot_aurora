import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from core.locomotion.phase_policy import PhaseActor
from core.locomotion.protocol import SCALE
from scripts.train_step_stop import demonstration, fit, teacher_labels


class StepStopTrainingTests(unittest.TestCase):
    def test_teacher_endpoints_and_feedback_in_joint_units(self):
        x = np.zeros((3, 17), dtype=np.float32)
        x[:, :12] = .2
        x[:, 12] = [0., .5, 1.]
        x[:, 13:] = [.01, -.02, .03, -.04]
        original = x.copy()
        targets = teacher_labels(x)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_allclose(targets[0], x[0, :12])
        np.testing.assert_allclose(targets[-1], np.zeros(12))
        for ankle in (4, 10):
            self.assertAlmostEqual(targets[1, ankle], .1 + (.2 * -.02 + .015 * -.04) / SCALE[ankle])
            self.assertAlmostEqual(targets[1, ankle+1], .1 + (.18 * .01 + .012 * .03) / SCALE[ankle+1])

    def test_teacher_rollout_and_heldout_labels_never_enter_the_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            gait = PhaseActor()
            with torch.no_grad():
                for p in gait.parameters():
                    p.zero_()
            path = Path(tmp) / 'gait.pt'
            gait.save(path)
            row, x, y = demonstration((path, 'train', 1234, .4, .30))
        self.assertIsNone(row['failure'])
        self.assertEqual((row['steps'], x.shape, y.shape), (2150, (80, 17), (80, 12)))
        np.testing.assert_allclose(y, teacher_labels(x), atol=2e-7)
        a, first, n = fit(x, y, x, y, seed=32, updates=30)
        b, other, _ = fit(x, y, x, y + 10, seed=32, updates=30)
        self.assertEqual(n, 5 * len(x))
        self.assertLess(first[-1]['validation_mse'], first[0]['validation_mse'])
        self.assertGreater(other[-1]['validation_mse'], 10.)
        for name, p in a.state_dict().items():
            torch.testing.assert_close(p, b.state_dict()[name], rtol=0, atol=0)
