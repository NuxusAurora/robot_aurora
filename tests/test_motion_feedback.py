import tempfile
import unittest
from pathlib import Path
import numpy as np
from pydantic import ValidationError
from simulation.motion_env import MotionEnv
from core.locomotion.policy import MotionActor
from core.locomotion.feedback_policy import FeedbackActor, FeedbackObservation, OBS_SIZE

class FeedbackTests(unittest.TestCase):
    def test_geometry_and_invalid_observations(self):
        env = MotionEnv('feedback-test')
        obs = FeedbackObservation.encode(env, np.zeros(12), 0.)
        self.assertEqual(len(obs.values), OBS_SIZE)
        np.testing.assert_allclose(obs.values[108:110], (0., 0.))
        self.assertGreater(obs.values[111], 0.)
        self.assertLess(obs.values[114], 0.)
        np.testing.assert_allclose(obs.values[-9:], -env.data.qpos[2])
        with self.assertRaises(ValidationError):
            FeedbackObservation(values=tuple([float('nan')]*OBS_SIZE))

    def test_roundtrip_and_protocol_isolation(self):
        obs = FeedbackObservation(values=tuple([0.]*OBS_SIZE))
        actor = FeedbackActor()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'feedback.pt'
            actor.save(path)
            self.assertEqual(actor.predict(obs), FeedbackActor.load(path).predict(obs))
            with self.assertRaises(FileExistsError): actor.save(path)
            with self.assertRaises(ValueError): MotionActor.load(path)
            legacy = Path(tmp)/'legacy.pt'
            MotionActor().save(legacy)
            with self.assertRaises(ValueError): FeedbackActor.load(legacy)

    def test_training_uses_feedback_and_guardian(self):
        from evolution.training.feedback_env import FeedbackTrainingEnv
        env = FeedbackTrainingEnv(horizon=2)
        obs, _ = env.reset(seed=40)
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertTrue(env.observation_space.contains(obs))
        env.physics.data.ctrl[0] += .1
        _, _, terminated, truncated, info = env.step(np.zeros(12))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['failure'], 'guardian')
