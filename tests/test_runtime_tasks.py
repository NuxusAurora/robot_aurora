import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from apps.runtime.tasks import execute_goal
from core.interfaces.brain import Goal
from core.memory.registry import Registry
from evolution.diagnosis.evidence import report_from_trials

ROOT = Path(__file__).resolve().parents[1]

class RuntimeTasksTests(unittest.TestCase):
    def test_stand_requires_independent_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = Registry(root/'memory')
            with self.assertRaisesRegex(ValueError, 'accepted'):
                execute_goal(Goal(goal='stand', skill='stand', max_duration=.02), registry, root/'episodes')
            self.assertFalse((root/'episodes').exists())

    def test_real_stop_and_emergency_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = Registry(root/'memory')
            for skill, status in (('stop', 'completed'), ('emergency_stop', 'emergency_stopped')):
                directory = execute_goal(Goal(goal=skill, skill=skill, max_duration=.02), registry, root/'episodes')
                report = json.loads((directory/'run.json').read_bytes())
                self.assertEqual(report['status'], status)
                self.assertEqual(report['control']['action'], skill)
            self.assertEqual(len(registry.history()), 2)

    def test_failed_runtime_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = Registry(root/'memory')
            with patch('apps.runtime.tasks.run_episode', side_effect=RuntimeError), self.assertRaises(RuntimeError):
                execute_goal(Goal(goal='stop', skill='stop', max_duration=.02), registry, root/'episodes')
            self.assertEqual(registry.history()[-1]['kind'], 'task_failed')

    def test_failure_extraction_requires_intact_evidence(self):
        trials = ROOT/'artifacts/reports/nb03/trials-20261204T151711Z-2adfe875'
        report = report_from_trials(trials)
        self.assertIn('8 recorded actor failures', report.problem)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'summary.json').write_bytes((trials/'summary.json').read_bytes())
            (root/'trials.jsonl').write_text('corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                report_from_trials(root)

    def test_natural_language_entry_falls_back_without_brain_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = subprocess.run([sys.executable, str(ROOT/'scripts/run_robot.py'), 'stand',
                                     '--brain-config', str(root/'missing'), '--registry', str(root/'memory'),
                                     '--output-root', str(root/'episodes')], capture_output=True, text=True,
                                     timeout=30, cwd=root)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout.splitlines()[-1])['status'], 'brain_unavailable')
            report, = (root/'episodes').glob('*/run.json')
            self.assertEqual(json.loads(report.read_bytes())['control']['action'], 'stop')
