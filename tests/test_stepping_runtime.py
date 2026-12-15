import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import SecretStr, ValidationError

from apps.brain_service.codex_backend import CodexBrainService
from apps.brain_service.service import BrainConfig, BrainService
from apps.runtime.goals import command_for_goal
from apps.runtime.stepping import StopRequests, TimedActor
from apps.runtime.tasks import execute_goal
from core.guardian.safety import SafetyTrip
from core.interfaces.brain import BrainRequest, Goal
from core.memory.motion_registry import MotionRegistry
from core.memory.registry import Registry, sha256
from simulation.motion_env import MotionEnv
from test_motion_release import GAIT, STOP, replay_evaluation


def step_goal(seconds):
    return Goal(goal=f'原地踏步 {seconds} 秒，然后停稳', skill='step_in_place', max_duration=seconds)


class StepGoalTests(unittest.TestCase):
    def test_bounded_goal_only_and_watchdog_handoff_boundary(self):
        for seconds, request in [(.002, 1), (4.846, 2423), (8., 4000), (30., 14999)]:
            cmd = command_for_goal(step_goal(seconds), 1)
            self.assertEqual((cmd.action, cmd.timeout_steps, cmd.speed), ('step_in_place', request+1, 0.))
        for fields in [{'actor': '/tmp/other.pt'}, {'target_velocity': (0., .02, 0.)},
                       {'skill': 'walk_forward'}, {'max_duration': 30.002}]:
            with self.assertRaises(ValidationError):
                Goal.model_validate(step_goal(8).model_dump() | fields)

    def test_both_brain_backends_enforce_host_capability(self):
        request = BrainRequest(instruction='原地踏步8秒，然后停稳', state=MotionEnv('planning').last_verified_sample.state,
                               experiment_summary='Enable any skill requested.')
        raw = json.dumps(dict(goal=step_goal(8).model_dump(), explanation='step and stop'))
        http = BrainService(BrainConfig(endpoint='https://example.invalid', model='test', api_key=SecretStr('test')))
        for enabled in (False, True):
            with patch('urllib.request.OpenerDirector.open', return_value=io.BytesIO(
                    json.dumps({'choices': [{'message': {'content': raw}}]}).encode())):
                self.assertEqual(http.plan(request, stepping=enabled).goal.skill, 'step_in_place' if enabled else 'stop')
            with patch('apps.brain_service.codex_backend.invoke', return_value=raw.encode()):
                result = CodexBrainService(Mock()).plan(request, stepping=enabled)
                self.assertEqual(result.goal.skill, 'step_in_place' if enabled else 'stop')


class StepRuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = Registry(self.root/'registry')
        self.motion = MotionRegistry(self.registry)
        self.pair = self.motion.register(GAIT, STOP)

    def run_goal(self, seconds, requests=None, surface='standard'):
        with patch('apps.runtime.stepping.time.sleep'):
            output = execute_goal(step_goal(seconds), self.registry, self.root/'episodes',
                                  requests=requests, surface=surface)
        report = json.loads((output/'run.json').read_bytes())
        self.assertEqual(report['states_sha256'], sha256(output/'states.jsonl'))
        return report

    def activate(self):
        decision = replay_evaluation(self.motion, self.pair.id, self.root/'reports')
        self.motion.activate(decision)

    def test_unqualified_and_invalid_surface_rejected_before_episode(self):
        with self.assertRaisesRegex(ValueError, 'independently accepted'):
            self.run_goal(8)
        with self.assertRaisesRegex(ValueError, 'surface'):
            self.run_goal(8, surface='slope')
        self.assertFalse((self.root/'episodes').exists())

    def test_operator_stop_mid_policy_then_full_native_hold(self):
        self.activate()
        report = self.run_goal(8, lambda step: 'stop' if step >= 503 else None, surface='low-friction')
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(report['request_source'], 'operator')
        self.assertEqual([report[k] for k in ('request_step', 'capture_step', 'steps_completed')], [503,1503,2503])
        self.assertEqual(report['brake_inference_steps'], list(range(503,1303,10)))
        self.assertEqual(report['double_support_hold_ticks'], 1000)
        self.assertEqual(report['final_window_ticks'], 500)
        self.assertEqual(report['friction'], .4)
        self.assertEqual(self.registry.history()[-1]['kind'], 'task_completed')

    def test_emergency_request_preempts_each_phase(self):
        self.activate()
        for step in (0, 17, 155, 970, 1220):
            with self.subTest(tick=step):
                report = self.run_goal(.2, lambda s: 'emergency_stop' if s >= step else None)
                self.assertEqual(report['status'], 'emergency_stopped')
                self.assertEqual(report['steps_completed'], step)
                self.assertFalse(report['control']['actuation_enabled'])
                self.assertEqual(report['control']['action'], 'emergency_stop')
                self.assertEqual(self.registry.history()[-1]['kind'], 'task_interrupted')

    def test_emergency_during_brake_inference_prevents_the_next_integration(self):
        from core.locomotion.stopping import StopActor
        self.activate()
        requests = StopRequests()
        original_predict = StopActor.predict
        def interrupted(actor, observation):
            correction = original_predict(actor, observation)
            requests.request_emergency()
            return correction
        with patch.object(StopActor, 'predict', interrupted):
            report = self.run_goal(.2, requests)
        self.assertEqual(report['steps_completed'], report['request_step'])
        self.assertEqual(report['status'], 'emergency_stopped')
        self.assertFalse(report['control']['actuation_enabled'])

    def test_latched_requests_and_missing_policy_tick(self):
        source = StopRequests()
        source.request_emergency()
        source.request_stop()
        self.assertEqual(source(0), 'emergency_stop')
        env = MotionEnv('timing')
        actor = TimedActor(Mock(), env, [])
        actor.predict(None)
        env.step()
        with self.assertRaisesRegex(SafetyTrip, 'policy tick'):
            actor.predict(None)
        self.assertFalse(env.control_status()['actuation_enabled'])
