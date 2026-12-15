import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fit_clearance import corrected_readout, profiles
from core.locomotion.phase_policy import PhaseActor
from core.locomotion.protocol import SCALE


class ClearanceFitTests(unittest.TestCase):
    def test_alternating_swing_targets_are_quiet_during_settle(self):
        times=np.array([0,1.99,7.65,13.65,19.65,25.65])
        result=profiles(times)
        np.testing.assert_array_equal(result[:2],0)
        np.testing.assert_array_equal(result[2:]>0.9,[[False,True],[True,False]]*2)

    def test_residual_in_radians_applies_only_to_chosen_swing_leg(self):
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            path=Path(directory)/'actor.pt'
            original=PhaseActor(); original.save(path)
            # Constant left swing profile, zero right swing profile.
            fitted=corrected_readout(path,np.zeros((128,2)),np.array([1.,0.]),.06)
            obs=torch.randn(4,135)
            delta=(fitted.net(obs)-original.net(obs)).numpy()*SCALE
            expected=np.zeros(12); expected[[0,3,4]]=[-.03,.06,-.03]
            np.testing.assert_allclose(delta,np.tile(expected,(4,1)),rtol=1e-5,atol=2e-7)
