import unittest

import numpy as np
import torch

from core.evaluator.slope_transfer import verified_flat
from core.locomotion.residual_footsteps import SHAPE, base_id, checkpoint, load_pair


class SlopeResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blobs = verified_flat()
        cls.parent_id = base_id(cls.blobs)

    def actors(self, weights):
        return load_pair(self.blobs, checkpoint(weights, self.parent_id))

    def test_zero_initialization_reproduces_both_frozen_parents(self):
        for actor in self.actors(np.zeros(SHAPE)).values():
            self.assertFalse(any(p.requires_grad for p in actor.parent.parameters()))
            for rise in (-.01, 0., .012):
                obs = [.52, .045, rise, .03, -.01, .01, .02, .04, 0., .01]
                self.assertEqual(actor.predict(obs), actor.parent.predict(obs))

    def test_flat_gate_symmetry_and_unsaturated_raw_terrain_input(self):
        weights = np.zeros(SHAPE)
        weights[6, 0], weights[7, 0] = .02, .03
        actors = self.actors(weights)
        obs = torch.tensor([.05, .01, .0, 0., 0., 0., 0., 0., 0., 0.])
        for side, actor in actors.items():
            self.assertEqual(actor.predict(obs), actor.parent.predict(obs))
            deltas = []
            for rise in (.005, .007):
                x = obs.clone()
                x[2] = rise
                deltas.append(np.array(actor.predict(x).unit) - actor.parent.predict(x).unit)
            hip = 0 if side == 'left' else 6
            self.assertGreater(deltas[1][hip], deltas[0][hip])
            self.assertEqual(np.sign(deltas[0][hip + 1]), -1 if side == 'left' else 1)

    def test_feedback_can_depend_on_phase_and_bounded_outputs_are_enforced(self):
        weights = np.zeros(SHAPE)
        weights[3, 3] = .08
        actor = self.actors(weights)['right']
        changes = []
        for phase in (.07, .46):
            x = torch.tensor([phase, .02, .006, 0., 0., 0., 0., 0., 0., 0.])
            x[6] = .02
            changes.append(actor.predict(x).unit[3] - actor.parent.predict(x).unit[3])
        self.assertGreater(changes[1], 5 * changes[0])
        extreme = self.actors(np.full(SHAPE, 1000.))['left']
        self.assertLessEqual(max(map(abs, extreme.predict(x).unit)), 1.)
        with self.assertRaises(ValueError):
            extreme.predict([float('nan')] * 10)

    def test_wrong_parent_schema_and_nonfinite_weights_are_rejected(self):
        config = checkpoint(np.zeros(SHAPE), self.parent_id)
        for bad in (dict(base_id='unrelated'), dict(schema='wrong'), dict(weights=[[1]])):
            with self.assertRaises(ValueError):
                load_pair(self.blobs, config | bad)
        with self.assertRaises(ValueError):
            checkpoint(np.full(SHAPE, np.inf), self.parent_id)
