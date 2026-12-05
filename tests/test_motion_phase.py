import tempfile,unittest
from pathlib import Path
import numpy as np
from core.locomotion.feedback_policy import FeedbackActor,FeedbackObservation
from core.locomotion.phase_policy import PhaseActor,PhaseObservation,harmonics
from simulation.motion_env import MotionEnv

class PhasePolicyTests(unittest.TestCase):
    def test_expansion_preserves_parent_and_protocol_isolation(self):
        env=MotionEnv('phase-test')
        base=FeedbackObservation.encode(env,np.zeros(12),6.8)
        expanded=PhaseObservation.encode(env,np.zeros(12),6.8)
        self.assertEqual(len(expanded.values),135)
        self.assertEqual(expanded.values[:125],base.values)
        np.testing.assert_allclose(harmonics(6.8),harmonics(18.8),atol=1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            parent=FeedbackActor();path=Path(tmp)/'parent.pt';parent.save(path)
            actor=PhaseActor.from_feedback(path)
            np.testing.assert_allclose(actor.predict(expanded).unit,parent.predict(base).unit,atol=1e-6)
            path3=Path(tmp)/'phase.pt';actor.save(path3)
            self.assertEqual(actor.predict(expanded),PhaseActor.load(path3).predict(expanded))
            with self.assertRaises(ValueError):FeedbackActor.load(path3)
            with self.assertRaises(ValueError):PhaseActor.load(path)
