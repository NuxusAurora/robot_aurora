import copy
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from core.evaluator.locomotion import decide, evaluate_pair
from core.locomotion.stopping import StopActor
from core.memory.motion_registry import MotionRegistry, stepping_available
from core.memory.registry import Registry, sha256

ROOT = Path(__file__).resolve().parents[1]
GAIT = ROOT/'evolution/candidates/low-friction-9rlw94My/rate/update-24000/actor.pt'
STOP = ROOT/'evolution/candidates/step-stop-P7UDyoOc/actor.pt'
ARCHIVE = ROOT/'artifacts/reports/nb08'


def archived_trials():
    research = json.loads((ARCHIVE/'step-stop-P7UDyoOc/summary.json').read_bytes())
    gait = {s: json.loads((ROOT / v['summary']['path']).with_name('trials.json').read_bytes())
            for s, v in research['gait_regression'].items()}
    stops = (ROOT / research['qualification']['path']).with_name('trials.jsonl')
    return {'gait': gait, 'stop': [json.loads(line) for line in stops.read_bytes().splitlines()]}


def replay_evaluation(registry, pair_id, reports):
    # Unit-test the publication transaction with recorded trials. The production CLI always runs physics.
    raw = archived_trials()
    with patch('core.evaluator.locomotion.ProcessPoolExecutor') as pool:
        pool.return_value.__enter__.return_value.map.side_effect = [
            raw['gait']['standard'], raw['gait']['low-friction'], raw['stop']]
        return evaluate_pair(registry, pair_id, reports)['evaluation_id']


class MotionDecisionTests(unittest.TestCase):
    def test_exact_heldout_coverage_and_physics_gate(self):
        raw = archived_trials()
        self.assertTrue(decide(raw)[0])
        for surface, key, value in [('standard', 'lift_events', [0, 0]), ('low-friction', 'seed', 17),
                                    ('standard', 'mechanical_work_j', 501)]:
            bad = copy.deepcopy(raw)
            bad['gait'][surface][0][key] = value
            self.assertFalse(decide(bad)[0])
        for key, value in [('double_support_hold_ticks', 999), ('max_hold_drift_m', .016),
                           ('capture_step', -1), ('max_final_linear_m_s', .031)]:
            bad = copy.deepcopy(raw)
            bad['stop'][0][key] = value
            self.assertFalse(decide(bad)[0])
        bad = copy.deepcopy(raw)
        bad['stop'][-1] = bad['stop'][0]
        self.assertFalse(decide(bad)[0])


class MotionRegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = Registry(self.root/'memory')
        self.motion = MotionRegistry(self.registry)
        self.pair = self.motion.register(GAIT, STOP)

    def assess(self, pair=None):
        return replay_evaluation(self.motion, (pair or self.pair).id, self.root/'reports')

    def test_immutable_pair_retry_wrong_parent_and_qualification_required(self):
        self.assertEqual(self.motion.register(GAIT, STOP), self.pair)
        self.assertEqual(len(self.registry.history()), 1)
        self.assertFalse(stepping_available(self.registry.root))
        other_stop = self.root/'other.pt'
        StopActor().save(other_stop, '0' * 64)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            self.motion.register(GAIT, other_stop)
        with self.assertRaisesRegex(ValueError, 'passing'):
            self.motion.activate(self.pair.id)
        with self.assertRaisesRegex(ValueError, 'no independently accepted'):
            with self.motion.task_pair():
                self.fail('unqualified pair entered runtime')
        self.assertFalse(stepping_available(self.root/'nonexistent'))
        self.assertFalse((self.root/'nonexistent').exists())

    def test_baseline_binding_rollback_stack_and_tampering(self):
        accepted = self.assess()
        alternate = self.root/'alternate.pt'
        StopActor().save(alternate, sha256(GAIT))
        second = self.motion.register(GAIT, alternate)
        stale = self.assess(second)
        self.motion.activate(accepted)
        release = self.motion.release_id()
        self.assertEqual(self.motion.activate(accepted), self.pair.id)
        self.assertEqual(self.motion.release_id(), release)
        self.assertEqual(self.motion.activate(self.assess()), self.pair.id)
        self.assertEqual(self.motion.release_id(), release)
        with self.assertRaisesRegex(ValueError, 'release changed'):
            self.motion.activate(stale)
        newer = self.assess(second)
        self.motion.activate(newer)
        self.assertEqual(self.motion.rollback(), self.pair.id)
        self.assertTrue(stepping_available(self.registry.root))
        self.assertIsNone(self.motion.rollback())
        self.assertFalse(stepping_available(self.registry.root))
        self.assertIsNone(self.registry.active_id())
        self.motion.activate(accepted)
        trials = self.root/'reports'/accepted/'trials.json'
        original = trials.read_bytes()
        trials.write_bytes(original+b' ')
        with self.assertRaisesRegex(ValueError, 'trials were modified'):
            with self.motion.task_pair():
                pass
        trials.write_bytes(original)
        self.pair.stop.write_bytes(b'corrupted snapshot')
        with self.assertRaisesRegex(ValueError, 'pair was modified'):
            with self.motion.task_pair():
                pass
        self.assertIsNone(self.motion.rollback())

    def test_task_pins_release_until_completion(self):
        self.motion.activate(self.assess())
        started = threading.Event()
        def rollback():
            started.set()
            return self.motion.rollback()
        with ThreadPoolExecutor(1) as pool:
            with self.motion.task_pair() as (pair, release, actors):
                self.assertEqual(pair.id, self.pair.id)
                self.assertEqual(len(actors), 2)
                job = pool.submit(rollback)
                self.assertTrue(started.wait(2))
                with self.assertRaises(TimeoutError):
                    job.result(timeout=.05)
                self.assertEqual(self.motion.release_id(), release)
            self.assertIsNone(job.result(timeout=3))
        self.assertIsNone(self.motion.active_id())
