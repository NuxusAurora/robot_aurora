import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from core.locomotion.phase_policy import PhaseActor
from core.locomotion.protocol import MotionCorrection
from core.locomotion.stopping import BRAKE_DECISIONS, StopActor, StopObservation
from simulation.motion_env import MotionEnv


class StopPolicyTests(unittest.TestCase):
    def test_inputs_are_the_request_target_clock_and_live_pelvis_feedback(self):
        state = MotionEnv('stop-encoding').last_verified_sample.state
        anchor = MotionCorrection.from_array(np.linspace(-.4, .4, 12))
        state = state.model_copy(update={'orientation': (.8, .6, 0., 0.), 'angular_velocity': (.2, -.3, .4)})
        obs = StopObservation.encode(state, anchor, 0)
        self.assertEqual(obs.values[:12], anchor.unit)
        self.assertEqual(obs.values[12:], (1 / BRAKE_DECISIONS, 1.2, 0., .2, -.3))
        other_sign = state.model_copy(update={'orientation': tuple(-q for q in state.orientation)})
        self.assertEqual(StopObservation.encode(other_sign, anchor, 0), obs)
        self.assertEqual(StopObservation.encode(state, anchor, BRAKE_DECISIONS - 1).values[12], 1.)
        for invalid in (-1, BRAKE_DECISIONS):
            with self.assertRaises(ValueError):
                StopObservation.encode(state, anchor, invalid)

    def test_weight_binding_roundtrip_limits_and_finite_normalization(self):
        obs = StopObservation(values=tuple([0.] * 17))
        actor = StopActor()
        with torch.no_grad():
            actor.net[-1].bias.fill_(3.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'actor.pt'
            actor.save(path, 'a' * 64)
            loaded = StopActor.load(path, 'a' * 64)
            self.assertEqual(loaded.predict(obs), actor.predict(obs))
            self.assertEqual(loaded.predict(obs).unit, (1.,) * 12)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                StopActor.load(path, 'b' * 64)
            with self.assertRaises(ValueError):
                PhaseActor.load(path)
            with self.assertRaises(FileExistsError):
                actor.save(path, 'a' * 64)
            loaded.scale.zero_()
            corrupt = Path(tmp) / 'corrupt.pt'
            loaded.save(corrupt, 'a' * 64)
            with self.assertRaisesRegex(ValueError, 'normalization'):
                StopActor.load(corrupt, 'a' * 64)
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                loaded.predict(obs)
