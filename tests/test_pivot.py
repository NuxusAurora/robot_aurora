import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from core.locomotion.pivot import FRAMES, PivotActor, angle_delta, heading, local_xy
from evolution.training.pivot import train_pivot


class PivotLearningTests(unittest.TestCase):
    def test_real_demonstrations_fit_reload_and_mirror_the_network(self):
        with TemporaryDirectory() as name:
            path = Path(name)/'pivot.pt'
            fit = train_pivot(path)
            actor = PivotActor.load(path)
            self.assertEqual(fit['samples'], 6000)
            self.assertLess(max(fit['mse']), 1.e-5)
            state = np.array([.003,.01,.02,-.01,.02,.01,.03,.04,.05])
            mirrored = state*np.array([1,-1,-1,1,1,-1,-1,-1,-1])
            left = np.array(actor.predict(168, 18., state).unit)
            right = np.array(actor.predict(168, -18., mirrored).unit)
            np.testing.assert_allclose(right.reshape(2,6),left.reshape(2,6)[::-1]*[1,-1,-1,1,1,-1])
            self.assertGreater(np.linalg.norm(left-actor.predict(168, 18., np.zeros(9)).unit), .03)
            self.assertGreater(np.linalg.norm(left-actor.predict(0, 18., state).unit), .05)
            for frame, angle, sensors in [(FRAMES, 18, state), (3, 25, state), (3,0,state), (3,12,[math.nan]*9)]:
                with self.assertRaises(ValueError):
                    actor.predict(frame, angle, sensors)
            corrupt = torch.load(path, weights_only=True)
            corrupt['sensors'].reverse()
            torch.save(corrupt, path)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                PivotActor.load(path)

    def test_body_frame_and_signed_heading_at_pi(self):
        q = (math.cos(3*math.pi/8), 0., 0., math.sin(3*math.pi/8))
        self.assertAlmostEqual(heading(q), 3*math.pi/4)
        np.testing.assert_allclose(local_xy((-1., 0.), math.pi), [1.,0.], atol=1.e-13)
        self.assertAlmostEqual(math.degrees(angle_delta(math.radians(-179), math.radians(179))), 2.)
