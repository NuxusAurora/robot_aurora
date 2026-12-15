import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from apps.runtime.missions import replay_jump
from core.evaluator.jump import qualify, verdict
from core.memory.registry import sha256
from evolution.training.jump import train
from simulation.jump import JumpActor, PhaseJumpActor, trial


def measured(seed=1):
    return dict(seed=seed, safety_trip=False, interrupted=False, steps=2250, initial_quiet_ticks=200,
                corrective_step=False, flights=1, flight_ticks=10, clearance_m=.005, drift_m=.02, quiet_ticks=1000,
                upward_m_s=.4, first_body_contact_step=None)


class JumpExperimentTests(unittest.TestCase):
    def test_phase_network_loads_with_feedback_and_bounded_symmetric_actions(self):
        from types import SimpleNamespace

        state = SimpleNamespace(linear_velocity=(.4, 0., -.2), orientation=(1., 0., 0., 0.),
                                angular_velocity=(0., .1, 0.))
        weights = np.zeros(PhaseJumpActor.SHAPE)
        weights[0, :100] = .25
        weights[1, -4] = 3.
        weights[2, -3] = .5
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'actor.npy'
            np.save(path, weights, allow_pickle=False)
            actor = JumpActor.load(path, sha256(path))
            for phase in (0., .374, 1.):
                np.testing.assert_allclose(actor.predict(phase, state).unit, [.25, 0, 0, 1., -.1, 0] * 2)
            with self.assertRaises(ValueError):
                actor.predict(1.01, state)
            with self.assertRaises(ValueError):
                JumpActor.load(path, '0' * 64)
            weights[0, 0] = np.nan
            np.save(path, weights, allow_pickle=False)
            with self.assertRaises(ValueError):
                JumpActor.load(path, sha256(path))

    def test_actor_bounds_and_zero_policy_cannot_pass_by_standing(self):
        with self.assertRaises(ValueError):
            JumpActor(np.full((3, 6), np.nan))
        row = trial(JumpActor(np.zeros((3, 6))), 1)
        self.assertEqual(row['steps'], 2250)
        self.assertTrue(verdict(row))
        self.assertEqual(row['flights'], 0)

    def test_verdict_requires_motion_stability_and_safety(self):
        self.assertFalse(verdict(measured()))
        for bad in (dict(steps=2249), dict(safety_trip=True), dict(flights=2), dict(quiet_ticks=999),
                    dict(first_body_contact_step=950), dict(corrective_step=True), dict(clearance_m=.004),
                    dict(drift_m=.06), dict(initial_quiet_ticks=0)):
            self.assertTrue(verdict(measured() | bad))

    def test_body_contact_prevents_a_later_foot_lift_counting_as_flight(self):
        archive = Path(__file__).resolve().parents[1] / 'artifacts/reports/jump-resume-20261205T1128Z/candidate-3'
        actor = JumpActor.load(archive/'actor.npy', '43239afce000b98534d55c21706e764ea94037bd222f20d7e1f3036acf647473')
        self.assertEqual(trial(actor, 73109)['flights'], 1)
        with patch('simulation.jump.has_body_ground_support', side_effect=lambda env, _: env.steps >= 700):
            collapsed = trial(actor, 73109)
        self.assertEqual(collapsed['first_body_contact_step'], 700)
        self.assertEqual(collapsed['flights'], 0)
        self.assertEqual(collapsed['clearance_m'], 0.)

    def test_training_continues_from_a_verified_phase_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'parent.npy'
            np.save(source, np.zeros(PhaseJumpActor.SHAPE), allow_pickle=False)
            digest = sha256(source)
            with patch('evolution.training.jump.trial', side_effect=lambda actor, seed: measured(seed)) as roll:
                candidate = train(root/'candidate', 71, source, parent_sha256=digest)
            self.assertTrue(all(isinstance(call.args[0], PhaseJumpActor) for call in roll.call_args_list))
            report = json.loads((candidate/'training.json').read_text())
            self.assertEqual((report['best'], report['parent_sha256'], sha256(candidate/'actor.npy')), (0, digest, digest))
            with self.assertRaisesRegex(ValueError, 'changed'):
                train(root/'bad', 72, source, parent_sha256='0' * 64)
            self.assertFalse((root/'bad').exists())

    def test_frozen_weights_and_holdout_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('evolution.training.jump.trial', side_effect=lambda actor, seed: measured(seed)) as roll:
                candidate = train(root/'new', 29)
            self.assertEqual(roll.call_count, 6)
            actor = candidate/'actor.npy'
            digest = sha256(actor)
            self.assertEqual(json.loads((candidate/'training.json').read_text())['sha256'], digest)
            with patch('core.evaluator.jump.trial', side_effect=lambda actor, seed: measured(seed)):
                evaluation = qualify(actor, digest, root/'evaluations')
            item = dict(model=digest, candidate=str(candidate), evaluation=evaluation)
            with patch('simulation.jump.trial', return_value=measured()) as replay:
                self.assertEqual(replay_jump(item, 1, False, None)['outcome'], 'passed')
                replay.assert_called_once()
            actor.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                replay_jump(item, 1, False, None)
