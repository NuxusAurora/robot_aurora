import tempfile
import unittest
from pathlib import Path
import numpy as np
from pydantic import ValidationError
from core.locomotion.policy import MotionActor,MotionObservation,OBS_SIZE
from evolution.training.motion_env import MotionTrainingEnv,REFERENCE

class MotionLearningTests(unittest.TestCase):
    def test_actor_roundtrip_and_bounded_output(self):
        observation=MotionObservation(values=tuple([0.]*OBS_SIZE))
        actor=MotionActor()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt';actor.save(path)
            restored=MotionActor.load(path)
            self.assertEqual(actor.predict(observation),restored.predict(observation))
            self.assertTrue(np.all(np.abs(restored.predict(observation).unit)<=1))
            with self.assertRaises(FileExistsError):actor.save(path)
        with self.assertRaises(ValidationError):MotionObservation(values=tuple([float('nan')]*OBS_SIZE))

    @unittest.skipUnless(REFERENCE.exists(),'reference curriculum must be generated first')
    def test_guarded_environment_counts_energy_and_complete_ticks(self):
        env=MotionTrainingEnv(horizon=2)
        obs,_=env.reset(seed=4)
        self.assertEqual(obs.shape,(OBS_SIZE,))
        self.assertTrue(np.isfinite(obs).all())
        env.step(np.zeros(12))
        _,_,term,trunc,info=env.step(np.zeros(12))
        self.assertFalse(term);self.assertTrue(trunc)
        self.assertEqual(info['steps'],20)
        self.assertGreater(info['energy_j'],0)
        with self.assertRaises(RuntimeError):env.step(np.zeros(12))

    @unittest.skipUnless(REFERENCE.exists(),'reference curriculum must be generated first')
    def test_external_control_write_is_rejected(self):
        env=MotionTrainingEnv(horizon=10);env.reset(seed=4)
        env.physics.data.ctrl[0]+=.1
        _,_,term,trunc,info=env.step(np.zeros(12))
        self.assertTrue(term);self.assertFalse(trunc)
        self.assertEqual(info['failure'],'guardian')
        self.assertFalse(env.physics.control_status()['actuation_enabled'])
