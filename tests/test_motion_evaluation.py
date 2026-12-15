import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import torch
from core.locomotion.policy import MotionActor
from core.locomotion.feedback_policy import FeedbackActor
from scripts import evaluate_motion
from scripts.evaluate_motion import trial

class MotionEvaluationTests(unittest.TestCase):
    def test_low_friction_trials_use_real_contacts_and_reject_a_stationary_actor(self):
        from core.locomotion.phase_policy import PhaseActor
        from simulation.motion_env import MotionEnv

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path=Path(tmp)/'actor.pt'
            actor=PhaseActor()
            for weight in actor.parameters():
                weight.zero_()
            actor.save(path)
            observed=[]
            def make_env(episode, terrain):
                env=MotionEnv(episode, terrain)
                observed.extend(float(c.friction[0]) for c in env.data.contact if env.robot.floor in c.geom)
                return env
            with patch.object(evaluate_motion,'MotionEnv',side_effect=make_env):
                result=trial((path,6200900,'feedback-v3'), terrain=evaluate_motion.LOW_FRICTION_TERRAIN)
        self.assertEqual(set(observed),{.4})
        self.assertEqual(result['lift_events'],[0,0])
        self.assertFalse(result['passed'])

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


class MotionEvaluationCommandTests(unittest.TestCase):
    def run_evaluator(self, root, arguments, run_trials, *, exit_code):
        reports = root / 'artifacts/reports/nb08'
        reports.mkdir(parents=True)
        actor = root / 'actor.pt'
        actor.write_bytes(b'test actor')
        with (patch.object(evaluate_motion, 'ROOT', root),
              patch.object(evaluate_motion, 'ProcessPoolExecutor') as pool,
              redirect_stdout(io.StringIO())):
            pool.return_value.__enter__.return_value.map.side_effect = run_trials
            if exit_code:
                with self.assertRaises(SystemExit) as error:
                    evaluate_motion.main([str(actor), *arguments])
                self.assertEqual(error.exception.code, exit_code)
            else:
                evaluate_motion.main([str(actor), *arguments])
        path, = reports.glob('*/summary.json')
        return json.loads(path.read_text())

    def test_surface_selects_independent_seeds_count_and_acceptance(self):
        cases = [
            ([], 500000, 20, None, evaluate_motion.POLICY, False, 0),
            (['--surface', 'low-friction'], 6240000, 16, .4, evaluate_motion.LOW_FRICTION_POLICY, False, 0),
            (['--surface', 'low-friction', '--trials', '2'], 6240000, 2, .4, evaluate_motion.LOW_FRICTION_POLICY, False, 2),
            (['--surface', 'low-friction'], 6240000, 16, .4, evaluate_motion.LOW_FRICTION_POLICY, True, 2),
        ]
        for arguments, first, count, friction, policy, fail_last, code in cases:
            with self.subTest(arguments=arguments, fail_last=fail_last), tempfile.TemporaryDirectory() as tmp:
                def run_trials(worker, tasks):
                    self.assertIs(worker.func, trial)
                    surface = worker.keywords['terrain']
                    self.assertEqual(surface.friction if surface else None, friction)
                    self.assertEqual([task[1] for task in tasks], list(range(first, first + count)))
                    return [{'passed': not (fail_last and index == count - 1)} for index in range(count)]

                summary = self.run_evaluator(Path(tmp), arguments, run_trials, exit_code=code)
                self.assertEqual(summary['policy'], policy)
                self.assertEqual(summary['qualified'], code == 0)
                self.assertEqual(summary['passed_trials'], count - int(fail_last))

    def test_changed_weights_cannot_produce_a_qualification_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def change_weights(worker, tasks):
                tasks[0][0].write_bytes(b'different weights')
                return [{'passed': True} for task in tasks]

            with self.assertRaisesRegex(RuntimeError, 'actor changed'):
                self.run_evaluator(root, ['--surface', 'low-friction'], change_weights, exit_code=0)
            self.assertFalse(list(root.rglob('summary.json')))
