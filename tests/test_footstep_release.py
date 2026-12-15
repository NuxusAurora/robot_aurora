import copy
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.evaluator.footstep_release import decide, evaluate
from core.evaluator.walking import verdict
from core.memory.footstep_registry import FootstepRegistry
from core.memory.registry import Registry
from test_footsteps import ARCHIVE, PAIR


def rows():
    return json.loads((ARCHIVE/'trials.json').read_bytes())


class FootstepReleaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = FootstepRegistry(Registry(self.root/'memory'))
        self.model = self.store.register(PAIR)

    def assessment(self, data=None):
        with patch('core.evaluator.footstep_release.ProcessPoolExecutor') as pool:
            pool.return_value.__enter__.return_value.map.return_value = data if data is not None else rows()
            return evaluate(self.store, self.model, 'standard', self.root/'reports', 1)

    def test_reject_missing_wrong_surface_model_or_duplicated_seed(self):
        original = rows()
        self.assertFalse(decide(original,'standard',.08,self.model))
        for change in [('surface','uneven'),('seed',0),('model','other'),('stride_m',.07)]:
            data = copy.deepcopy(original)
            data[1][change[0]] = change[1]
            with self.assertRaises(ValueError):
                decide(data,'standard',.08,self.model)
        with self.assertRaises(ValueError):
            decide(original[:-1],'standard',.08,self.model)

    def test_measured_footfall_invariants_and_final_hold(self):
        base = rows()[2]
        for key, value in [('side','left'),('flights',[]),('support_loss_ticks',1),('support_drift_m',.02)]:
            bad = copy.deepcopy(base)
            bad['phases'][0][key] = value
            self.assertTrue(verdict(bad,2,'right',.08))
        bad = copy.deepcopy(base)
        flight = max(bad['phases'][0]['flights'], key=lambda f:f['peak_m'])
        for key, value in [('lead_m',.05),('clear_ticks',49),('airborne_dx_m',.039)]:
            old = flight[key]
            flight[key] = value
            self.assertTrue(verdict(bad,2,'right',.08))
            flight[key] = old
        self.assertTrue(verdict(base|dict(hold_ticks=999),2,'right',.08))
        self.assertTrue(verdict(base|dict(pelvis_dx_m=0),2,'right',.08))
        self.assertTrue(verdict(base,3,'right',.08))

    def test_activation_requires_qualification_and_stale_evidence_cannot_win(self):
        self.assertEqual(self.store.register(PAIR),self.model)
        self.assertIsNone(self.store.lookup('standard',.08))
        bad = rows()
        bad[0]['hold_ticks']=1
        rejected,_ = self.assessment(bad)
        with self.assertRaises(ValueError):
            self.store.activate(rejected['evaluation'])
        decision,_ = self.assessment()
        stale,_ = self.assessment()
        release = self.store.activate(decision['evaluation'])
        self.assertEqual(self.store.activate(decision['evaluation']),release)
        with self.assertRaisesRegex(ValueError,'baseline'):
            self.store.activate(stale['evaluation'])
        lookup=self.store.lookup('standard',.07)
        self.assertEqual((lookup['stride'],lookup['model']),(.08,self.model))
        self.assertIsNone(self.store.lookup('uneven',.08))
        self.assertIsNone(self.store.lookup('standard',.07,exact=True))
        with ThreadPoolExecutor(1) as pool:
            with self.store.pinned('standard',.08):
                future=pool.submit(self.store.rollback,'standard',.08)
                with self.assertRaises(TimeoutError):
                    future.result(.05)
            self.assertIsNone(future.result(2))
        self.assertIsNone(self.store.lookup('standard',.08))

    def test_tampering_with_trials_and_snapshot_prevents_execution(self):
        decision, path = self.assessment()
        self.store.activate(decision['evaluation'])
        trials = path.parent/'trials.json'
        original = trials.read_bytes()
        trials.write_bytes(original + b' ')
        with self.assertRaisesRegex(ValueError,'evidence'), self.store.pinned('standard',.08):
            pass
        trials.write_bytes(original)
        (self.store.root/self.model/'left.pt').write_bytes(b'not the registered model')
        with self.assertRaisesRegex(ValueError,'modified'), self.store.pinned('standard',.08):
            pass

    def test_restart_reads_only_this_rounds_registered_decision(self):
        from apps.runtime.qualification import qualify
        decision, path = self.assessment()
        with patch('core.evaluator.footstep_release.evaluate', side_effect=AssertionError('repeated qualification')):
            recovered=qualify(self.store.registry,'walk',self.model,'standard',self.root/'reports',1)
        self.assertEqual((recovered['id'],recovered['passed']),(decision['evaluation'],True))
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'modified'):
            qualify(self.store.registry,'walk',self.model,'standard',self.root/'reports',1)
