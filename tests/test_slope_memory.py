from concurrent.futures import Future
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core.evaluator.slope_memory import FIRST_ARCHIVE, accepted_first, qualify, suite, trial
from core.evaluator.slope_transfer import verified_flat
from core.locomotion.residual_footsteps import SHAPE, base_id, cycle_length, timed_checkpoint
from core.memory.registry import sha256
from evolution.experiments.slope_memory import (SEEDS, historical_sensitivity, movement_rank,
                                                proposals, search_arm)
from scripts.trace_slope_support import COLUMNS, summarize


class LocalPool:
    map = staticmethod(map)

    def submit(self, function, *args):
        result = Future()
        result.set_result(function(*args))
        return result


class SlopeMemoryPolicyTests(unittest.TestCase):
    def test_timing_is_conditioned_on_real_rise_and_fits_the_existing_watchdog(self):
        self.assertEqual(cycle_length(.3, 0.), 600)
        self.assertEqual(cycle_length(0., .02), 600)
        self.assertEqual(cycle_length(.3, .08*.035/2), 510)
        self.assertEqual(cycle_length(.3, .02), 420)
        for value in (-.1, .36, float('nan')):
            with self.assertRaises(ValueError):
                timed_checkpoint(np.zeros(SHAPE), 'parent', value)
        with self.assertRaises(ValueError):
            cycle_length(.2, float('nan'))

    def test_zero_timing_change_replays_the_archived_guarded_trial(self):
        blobs = verified_flat()
        first, _ = accepted_first(blobs)
        archived = json.loads((FIRST_ARCHIVE.parent/'inherited/generation-00.json').read_bytes())['screens'][0]
        row = trial(blobs, timed_checkpoint(first['weights'], base_id(blobs), 0.), archived['case'])
        self.assertEqual(row['phases'], archived['trial']['phases'])
        self.assertEqual(row['control'], archived['trial']['control'])

    def test_trace_uses_first_crossing_and_retains_load_direction_and_phase(self):
        block = np.zeros((4, len(COLUMNS)))
        block[:,0] = 1
        block[:,2] = [.1, .4, .75, 1.]
        block[:,3] = [-.001, -.003, -.016, -.017]
        block[:,5:7] = [90., 120.]
        block[:,13] = -.001
        event, = summarize(block)
        self.assertEqual(event['first_2mm']['phase'], .4)
        self.assertEqual(event['first_15mm']['phase'], .75)
        self.assertEqual(event['peak_mm'], 17.)
        self.assertEqual(event['peak']['forefoot_n'], 120.)


class SlopeMemorySearchTests(unittest.TestCase):
    def test_drift_ranks_only_otherwise_correct_footsteps(self):
        archived = json.loads((FIRST_ARCHIVE.parent/'inherited/generation-00.json').read_bytes())['screens'][0]
        row, case = archived['trial'], archived['case']
        rank = movement_rank(row, case)
        self.assertEqual(rank[:3], (False, True, 2))
        better = copy.deepcopy(row)
        for p in better['phases']:
            p['support_drift_m'] = .0151
        self.assertGreater(movement_rank(better, case), rank)
        for p in better['phases']:
            p['support_drift_m'] = .001
        self.assertTrue(movement_rank(better, case)[0])
        better['phases'][0]['flights'] = []
        self.assertLess(movement_rank(better, case), rank)

    def test_only_matched_first_slope_evidence_can_shape_the_prior(self):
        prior, source = historical_sensitivity()
        self.assertEqual(len(source['pairs']), 4)
        self.assertGreater(prior[4], prior[6])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in source['files']:
                (folder/name).write_bytes((FIRST_ARCHIVE/name).read_bytes())
            path = folder/'generation-01.json'
            data = json.loads(path.read_bytes())
            data['screens'][0]['case']['degrees'] = 2.
            path.write_text(json.dumps(data))
            with patch('evolution.experiments.slope_memory.FIRST_ARCHIVE', folder), self.assertRaises(ValueError):
                historical_sensitivity()

    def test_history_changes_joint_search_while_the_timing_probes_stay_paired(self):
        start = timed_checkpoint(np.zeros(SHAPE), 'parent', 0.)
        prior, _ = historical_sensitivity()
        stock = proposals(start, np.zeros_like(prior), SEEDS[0], 1)
        guided = proposals(start, prior, SEEDS[0], 1)
        self.assertEqual(stock[:2], guided[:2])
        self.assertNotEqual(stock[2:], guided[2:])
        self.assertEqual(guided, proposals(start, prior, SEEDS[0], 1))
        self.assertEqual(len(guided), 8)
        for a, b in zip(guided[2::2], guided[3::2]):
            np.testing.assert_allclose(a['residual']['weights'], -np.asarray(b['residual']['weights']))

    def test_qualification_and_generalization_seeds_are_disjoint(self):
        used = set()
        for replica in range(len(SEEDS)):
            for batch in [suite(replica, j) for j in range(3)] + [suite(replica, 0, generalization=True)]:
                seeds = {c['seed'] for c in batch}
                self.assertEqual(len(seeds), len(batch))
                self.assertFalse(used & seeds)
                used.update(seeds)
        self.assertEqual({(c['degrees'], c['first']) for c in suite(0, 0)},
                         {(g, s) for g in (0., 1., 2.) for s in ('left','right')})

    def test_cost_includes_every_proposal_monitor_and_independent_submission(self):
        blobs = verified_flat()
        first, digest = accepted_first(blobs)
        def training(blobs, case, gait):
            passed = gait['shortening'] > .1
            return dict(gait=gait, rank=(passed, True, case['steps'], 1., 0.),
                        row=dict(completed_ticks=case['steps']))
        def evaluator(pool, blobs, path, directory, cases):
            return dict(sha256=sha256(path), ticks=10*len(cases), passed=True)
        with tempfile.TemporaryDirectory() as tmp, \
                patch('evolution.experiments.slope_memory.training_trial', side_effect=training), \
                patch('evolution.experiments.slope_memory.qualify', side_effect=evaluator):
            result = search_arm(LocalPool(), blobs, 'weights', 0, first, digest, np.ones(12), Path(tmp)/'run')
            self.assertEqual(result['train_trials'], 10)
            self.assertEqual(result['ticks_to_qualified'], 9*2 + 10 + 6*10)
            self.assertTrue(result['reached'])
            self.assertEqual(json.loads((Path(tmp)/'run/start.json').read_text())['memory'], [0.]*12)

    def test_changed_snapshot_is_rejected_by_independent_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'candidate.json'
            path.write_text('{}')
            def mutate(*_):
                path.write_text('{"changed":true}')
                return dict(completed_ticks=1)
            with patch('core.evaluator.slope_memory.trial', side_effect=mutate), \
                    patch('core.evaluator.slope_memory.reasons', return_value=[]), self.assertRaises(ValueError):
                qualify(LocalPool(), {}, path, Path(tmp)/'decision', [dict(degrees=2.)])
