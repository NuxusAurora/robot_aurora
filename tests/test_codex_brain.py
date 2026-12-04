import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from apps.brain_service.codex_backend import CodexConfig, CodexBrainService, output_schema
from core.interfaces.brain import BrainRequest
from simulation.mujoco_env import MujocoEnv

class CodexBrainTests(unittest.TestCase):
    def setUp(self):
        self.request = BrainRequest(instruction='站立两秒', state=MujocoEnv('codex-test').last_verified_sample.state)
        import tempfile
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.config = CodexConfig(budget_path=Path(temporary.name)/'budget.sqlite3', executable=Path('/test/codex'), model='configured-model', timeout_s=1.)

    def test_restricted_command_and_valid_reply(self):
        def launch(command, **kwargs):
            self.assertIn('read-only', command)
            self.assertIn('--ignore-user-config', command)
            self.assertIn('shell_tool', command)
            self.assertIn('multi_agent', command)
            self.assertTrue(kwargs['start_new_session'])
            reply = Path(command[command.index('--output-last-message')+1])
            reply.write_text(json.dumps({'goal': {'goal': 'stand', 'skill': 'stand', 'max_duration': 2.},
                                        'explanation': 'ready'}))
            return MagicMock(returncode=0)
        with patch('subprocess.Popen', side_effect=launch):
            response = CodexBrainService(self.config).plan(self.request)
        self.assertEqual(response.goal.skill, 'stand')

    def test_timeout_kills_process_group_and_falls_back(self):
        process = MagicMock(pid=123)
        process.communicate.side_effect = subprocess.TimeoutExpired('codex', 1.)
        with patch('subprocess.Popen', return_value=process), patch('os.killpg') as kill:
            reply = CodexBrainService(self.config).plan(self.request)
        kill.assert_called_once()
        process.wait.assert_called_once()
        self.assertEqual(reply.goal.skill, 'stop')

    def test_missing_cli_fails_closed(self):
        with patch('subprocess.Popen', side_effect=FileNotFoundError):
            self.assertEqual(CodexBrainService(self.config).plan(self.request).goal.skill, 'stop')

    def test_schema_required_fields_and_array_items(self):
        schema = output_schema()
        self.assertEqual(set(schema['required']), set(schema['properties']))
        self.assertNotIn('prefixItems', json.dumps(schema))
        self.assertFalse(schema['additionalProperties'])

    def test_configured_factory_validates_provider_and_model(self):
        import tempfile
        from apps.brain_service.factory import configured_service
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'brain.json'
            path.write_text(json.dumps({'backend': 'codex', 'executable': '/test/codex', 'model': 'explicit'}))
            service = configured_service(path)
            self.assertEqual(service.config.model, 'explicit')
            path.write_text(json.dumps({'backend': 'unknown'}))
            with self.assertRaises(ValueError):
                configured_service(path)

    def test_budget_exhaustion_never_starts_a_process(self):
        from core.memory.cognition_budget import CallBudget
        config = self.config.model_copy(update={'daily_call_limit': 1})
        CallBudget(config.budget_path).reserve(config.model, 1)
        with patch('subprocess.Popen') as launch:
            reply = CodexBrainService(config).plan(self.request)
        launch.assert_not_called()
        self.assertEqual(reply.goal.skill, 'stop')
        self.assertEqual(reply.explanation, 'codex_daily_budget_exhausted')
