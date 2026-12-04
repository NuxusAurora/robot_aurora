import io
import json
import unittest
from unittest.mock import patch
from pydantic import SecretStr, ValidationError
from apps.brain_service.service import BrainConfig, BrainService, NoRedirect
from apps.runtime.goals import command_for_goal
from core.interfaces.brain import BrainRequest, Goal, DefectReport
from simulation.mujoco_env import MujocoEnv

class BrainTests(unittest.TestCase):
    def setUp(self):
        self.request = BrainRequest(instruction='站立', state=MujocoEnv('brain-test').last_verified_sample.state)
        self.config = BrainConfig(endpoint='https://example.invalid/chat/completions', model='configured-model',
                                  api_key=SecretStr('test-secret'))

    def test_offline_safe_goal(self):
        reply = BrainService(None).plan(self.request)
        self.assertEqual(command_for_goal(reply.goal, 1).action, 'stop')

    def test_valid_response_and_timeout(self):
        content = {'goal': {'goal': 'stand', 'skill': 'stand', 'max_duration': 30.}, 'explanation': 'ready'}
        raw = json.dumps({'choices': [{'message': {'content': json.dumps(content)}}]}).encode()
        with patch('urllib.request.OpenerDirector.open', return_value=io.BytesIO(raw)) as opened:
            reply = BrainService(self.config).plan(self.request)
        self.assertEqual(command_for_goal(reply.goal, 3).parameters.timeout_steps, 15000)
        self.assertEqual(opened.call_args.kwargs['timeout'], 10.)
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('test-secret')):
            reply = BrainService(self.config).plan(self.request)
        self.assertEqual(reply.goal.skill, 'stop')
        self.assertNotIn('test-secret', reply.model_dump_json())

    def test_reject_motor_targets_and_unverified_motion(self):
        for extra in ({'motor': [1.]}, {'skill': 'walk_forward'}, {'target_velocity': (1., 0., 0.)},
                      {'max_duration': float('nan')}, {'max_duration': 31.}):
            with self.assertRaises(ValidationError):
                Goal.model_validate({'goal': 'test', 'skill': 'stand', 'max_duration': 1., **extra})
        with self.assertRaises(ValidationError):
            DefectReport(target='standing_cerebellum', problem='tilt', evidence=('run',), priority='high',
                         expected_improvement='recover', regression_requirements=('guardian',))

    def test_bad_remote_data_fails_closed(self):
        for raw in (b'bad', b'x'*65537, b'{"choices": []}'):
            with patch('urllib.request.OpenerDirector.open', return_value=io.BytesIO(raw)):
                self.assertEqual(BrainService(self.config).plan(self.request).goal.skill, 'stop')

    def test_no_redirect_or_plaintext_transport(self):
        with self.assertRaises(ValueError):
            NoRedirect().redirect_request(None, None, 302, '', {}, 'https://other.invalid')
        config = self.config.model_copy(update={'endpoint': 'http://example.invalid'})
        with patch('urllib.request.OpenerDirector.open') as opened:
            self.assertEqual(BrainService(config).plan(self.request).goal.skill, 'stop')
            opened.assert_not_called()

    def test_existing_instance_revalidated(self):
        forged = Goal.model_construct(goal='unsafe', skill='walk_forward', max_duration=1.)
        with self.assertRaises(ValidationError):
            command_for_goal(forged, 1)
