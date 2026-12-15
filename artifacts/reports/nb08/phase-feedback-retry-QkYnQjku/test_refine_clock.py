import unittest

import numpy as np
import torch

from fit_components import CLOCK, HERE, ROOT
from refine_clock import fit_clock
from scripts.distill_phase_demonstrations import load_demonstration
from scripts.train_counterfactual_phase import harmonics


class PhaseTimingTests(unittest.TestCase):
    def test_learns_both_swing_pulses_and_initial_settle_from_sampled_targets(self):
        torch.set_num_threads(2)
        data = ROOT/'artifacts/reports/nb08'
        obs, _ = load_demonstration(data/'teacher-demonstrations-v1/seed-1007.npz')
        x = np.column_stack((obs, [harmonics(i*.02) for i in range(len(obs))]))[:, CLOCK]
        with np.load(data/'reference_shallow_crouch.npz') as reference:
            target = reference['actions'][:-1]
        model = fit_clock(x, target)
        with torch.no_grad():
            error = model(torch.from_numpy(x).float()).numpy() - target
        # Both knees must track the left/right reference across startup and cyclic motion.
        for axis in (3, 9):
            self.assertLess(np.max(abs(error[:,axis])), .04)
            self.assertLess(np.sqrt(np.mean(error[:,axis]**2)), .004)
