import tempfile
import unittest
from pathlib import Path
import torch
from core.locomotion.policy import MotionActor
from core.locomotion.feedback_policy import FeedbackActor
from scripts.evaluate_motion import trial

class MotionEvaluationTests(unittest.TestCase):
    def test_standing_still_does_not_pass_as_stepping(self):
        torch.set_num_threads(1)
        actor=MotionActor()
        with torch.no_grad():
            for p in actor.parameters():p.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt';actor.save(path)
            result=trial((path,500000))
        self.assertFalse(result['passed'])
        self.assertEqual(result['lift_events'],[0,0])
        self.assertIn('insufficient sustained lifts on both feet',result['reasons'])

    def test_feedback_standing_is_also_rejected(self):
        torch.set_num_threads(1)
        actor=FeedbackActor()
        with torch.no_grad():
            for p in actor.parameters():p.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt';actor.save(path)
            result=trial((path,500001,'feedback-v2'))
        self.assertFalse(result['passed'])
        self.assertEqual(result['lift_events'],[0,0])
        self.assertIn('insufficient sustained lifts on both feet',result['reasons'])

    def test_phase_standing_is_also_rejected(self):
        from core.locomotion.phase_policy import PhaseActor
        torch.set_num_threads(1)
        actor=PhaseActor()
        with torch.no_grad():
            for p in actor.parameters():p.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt';actor.save(path)
            result=trial((path,500002,'feedback-v3'))
        self.assertFalse(result['passed'])
        self.assertEqual(result['lift_events'],[0,0])
        self.assertIn('insufficient sustained lifts on both feet',result['reasons'])
