import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from apps.runtime.qualification import activate, qualify, register_candidate
from core.evaluator.turn_release import CASES, REQUEST_SEED, cases_for, decide, evaluate
from core.evaluator.turning import verdict
from core.interfaces.mission import Objective
from core.memory.footstep_registry import FootstepRegistry, TurnWalkRegistry
from core.memory.registry import Registry
from simulation.walking import walk


ARCHIVE = Path(__file__).resolve().parents[1]/'artifacts/reports/nb14'


class TurnReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((ARCHIVE/'qualification/trials.json').read_bytes())
        cls.decision = json.loads((ARCHIVE/'qualification/decision.json').read_bytes())

    def test_physical_suite_and_forward_axis_after_half_turn(self):
        model = self.decision['model']
        self.assertEqual(decide(self.rows, 'standard', .08, model), [])
        with self.assertRaises(ValueError):
            decide(self.rows[:-1], 'standard', .08, model)
        row = self.rows[0]
        self.assertLess(row['phases'][0]['flights'][-1]['landing_xy_m'][0],
                        row['phases'][0]['flights'][-1]['takeoff_xy_m'][0])
        for defect in ('opposite', 'wrong_axis', 'order', 'support', 'extra_step', 'stop', 'skipped'):
            bad = copy.deepcopy(row)
            turn = bad['turn']
            if defect == 'opposite':
                turn['yaw_samples'] = [[tick, -yaw] for tick, yaw in turn['yaw_samples']]
                turn['handoff']['heading_rad'] *= -1
                turn['handoff']['signed_degrees'] *= -1
            elif defect == 'wrong_axis':
                flight = max(bad['phases'][0]['flights'], key=lambda f: f['clear_ticks'])
                flight['landing_xy_m'][0] = flight['takeoff_xy_m'][0]+.08
            elif defect == 'order':
                turn['handoff']['tick'] += 100
            elif defect == 'support':
                turn['swings'][0]['support_loss_ticks'] = 1
            elif defect == 'extra_step':
                turn['settle_flight_ticks'] = 100
            elif defect == 'stop':
                bad['double_support_ticks'] -= 1
            else:
                turn['yaw_samples'].pop(20)
            with self.subTest(defect=defect):
                self.assertTrue(verdict(bad,180,1,'right',.08))

    def test_closed_release_recovery_tampering_and_rollback(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            reg = Registry(root/'memory')
            store = TurnWalkRegistry(reg)
            key = register_candidate(reg, 'turn_then_walk', ARCHIVE/'candidate')
            self.assertEqual(key,self.decision['model'])
            with self.assertRaises(ValueError):
                store.activate('no qualification')
            with patch('core.evaluator.footstep_release.ProcessPoolExecutor') as pool:
                pool.return_value.__enter__.return_value.map.return_value = self.rows
                decision, path = evaluate(store,key,'standard',root/'reports',1)
            with patch('core.evaluator.turn_release.evaluate', side_effect=AssertionError('qualification repeated')):
                recovered = qualify(reg,'turn_then_walk',key,'standard',root/'reports',1)
            self.assertEqual(recovered['id'],decision['evaluation'])
            release = activate(reg,'turn_then_walk',key,recovered['id'])
            self.assertTrue(release)
            self.assertIsNone(FootstepRegistry(reg).lookup('standard',.08))
            self.assertIsNone(store.rollback('standard', .08))
            self.assertIsNone(store.lookup('standard',.08))
            store.activate(recovered['id'])
            trials = path.parent/'trials.json'
            original = trials.read_bytes()
            trials.write_bytes(original+b' ')
            with self.assertRaisesRegex(ValueError,'evidence'), store.pinned('standard',.08):
                pass
            trials.write_bytes(original)
            (store.root/key/'pivot.pt').write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError,'modified'), store.pinned('standard',.08):
                pass

    def test_qualification_requires_a_new_requested_combination_before_release(self):
        ob = Objective(instruction='向右转六十度，然后前进一步。', kind='turn_then_walk', turn_degrees=-60, steps=1)
        self.assertEqual(cases_for(180,1,'right'), CASES)
        self.assertEqual(cases_for(-60,1,'right')[-1], (REQUEST_SEED, -60, 1, 'right'))
        with TemporaryDirectory() as name, patch('core.evaluator.footstep_release.ProcessPoolExecutor') as pool:
            store = TurnWalkRegistry(Registry(Path(name)/'memory'))
            key = store.register(ARCHIVE/'candidate')
            pool.return_value.__enter__.return_value.map.return_value = self.rows
            with self.assertRaisesRegex(ValueError, 'omitted the frozen mission'):
                evaluate(store,key,'standard',Path(name)/'reports',1,objective=ob)
            self.assertIsNone(store.lookup('standard',.08))

    def test_operator_stop_during_turn_prevents_the_forward_step(self):
        import torch
        from core.locomotion.footsteps import FootActor, SIDES
        from core.locomotion.pivot import PivotActor
        torch.set_num_threads(1)
        actors = {s: FootActor.load(ARCHIVE/f'candidate/{s}.pt',s,.08) for s in SIDES}
        actors['pivot'] = PivotActor.load(ARCHIVE/'candidate/pivot.pt')
        for signal, action in [('emergency_stop','emergency_stop'), ('stop','stop')]:
            with self.subTest(signal=signal):
                row = walk(actors,1,'right',.08,turn_degrees=180,
                           requests=lambda tick: signal if tick>=1500 else None)
                self.assertTrue(row['interrupted'])
                self.assertEqual(row['phases'], [])
                self.assertEqual(row['control']['action'], action)
                if signal == 'emergency_stop':
                    self.assertEqual(row['completed_ticks'],1500)
                    self.assertFalse(row['control']['actuation_enabled'])
