import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from pydantic import ValidationError
from core.interfaces.brain import DefectReport
from evolution.diagnosis.planner import propose, TrainingPlan
from evolution.experiments.search import offspring
from apps.evolution_service.service import execute

def defect():
    return DefectReport(target='standing_cerebellum', problem='contact sensitivity', evidence=('episode:test',),
                        priority='normal', expected_improvement='reduce failures',
                        regression_requirements=('static_standing', 'push_recovery', 'guardian'))

class EvolverTests(unittest.TestCase):
    def test_plan_budget_and_untrusted_fields(self):
        plan = propose(defect())
        for extra in ({'timesteps': 500001}, {'envs': 9}, {'guardian_limit': 10}, {'seed': -1}):
            with self.assertRaises(ValidationError):
                TrainingPlan.model_validate({**plan.model_dump(), **extra})

    def test_mutation_preserves_report_and_budget(self):
        plan = propose(defect())
        children = offspring(plan, 1)
        self.assertEqual(len({p.seed for p in children}), 3)
        for child in children:
            self.assertEqual(child.report, plan.report)
            self.assertEqual(child.timesteps, plan.timesteps)
        with self.assertRaises(ValueError):
            offspring(plan, 0)

    def test_service_records_proposal_and_only_calls_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / 'candidate'
            candidate.mkdir()
            plan = propose(defect(), timesteps=16, envs=1)
            with patch('apps.evolution_service.service.train', return_value=candidate) as train:
                self.assertEqual(execute(plan, root, root / 'parent.zip'), candidate)
            train.assert_called_once_with(root, 16, plan.seed, 'contact', 1, root / 'parent.zip')
            self.assertEqual(TrainingPlan.model_validate_json((candidate / 'proposal.json').read_bytes()), plan)

    def test_codex_planner_cannot_change_budget_or_evidence(self):
        from apps.brain_service.codex_backend import CodexConfig
        from apps.evolution_service.planner import plan_with_codex
        config = CodexConfig(executable=Path('/test/codex'), model='configured')
        plan = propose(defect(), timesteps=16, envs=1, seed=1)
        with patch('apps.evolution_service.planner.invoke', return_value=plan.model_dump_json()):
            self.assertEqual(plan_with_codex(config, defect(), timesteps=16, envs=1, seed=1), plan)
        wrong = plan.model_copy(update={'timesteps': 32})
        with patch('apps.evolution_service.planner.invoke', return_value=wrong.model_dump_json()):
            with self.assertRaisesRegex(ValueError, 'budget'):
                plan_with_codex(config, defect(), timesteps=16, envs=1, seed=1)
