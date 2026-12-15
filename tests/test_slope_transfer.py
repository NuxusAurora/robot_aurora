import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core.evaluator.slope_transfer import (ACCEPTANCE, FIRST, SECOND, UNSEEN, angles, cases, reasons,
                                           verified_flat)
from core.locomotion.residual_footsteps import SHAPE, base_id, checkpoint
from evolution.experiments.slope_transfer import mutations, search, training_cases
from scripts.run_slope_transfer import experiment
from simulation.terrains.catalog import Terrain
from simulation.walking import surface_spec


class LocalPool:
    map = staticmethod(map)


class SlopeEvaluationTests(unittest.TestCase):
    def test_conditions_partition_seed_sets_and_hold_out_intermediate_grade(self):
        self.assertEqual([c['degrees'] for c in cases('final')], [0.,0.,FIRST,FIRST,SECOND,SECOND,UNSEEN,UNSEEN])
        first = {case['seed'] for case in cases('first')}
        final = {case['seed'] for case in cases('final')}
        training = {case['seed'] for degrees in (FIRST, SECOND) for case in training_cases(degrees)}
        self.assertFalse(first & final or training & (first | final))
        self.assertTrue(all(case['steps'] == 10 for case in cases('final')))
        self.assertNotIn(UNSEEN, [case['degrees'] for degree in (FIRST, SECOND) for case in training_cases(degree)])
        for invalid in ('bad', 'flat'):
            with self.assertRaises(ValueError):
                cases(invalid)

    def test_real_slope_scene_and_terrain_relative_evidence(self):
        terrain = Terrain(surface_spec('slope', slope_deg=2.))
        self.assertAlmostEqual(terrain.height(.08, 0.), .08 * np.tan(np.deg2rad(2.)))
        self.assertEqual(surface_spec('standard').kind, 'flat')
        for surface, deg in [('standard', 1.), ('slope', None), ('slope', 17.)]:
            with self.assertRaises(ValueError):
                surface_spec(surface, slope_deg=deg)
        # The archived flat ten-step telemetry passes the walking criteria. Even perfect
        # steps cannot count as ascent without the right physical plane and measured rises.
        row = json.loads((ACCEPTANCE.parent / 'trials.json').read_bytes())[-1]
        case = dict(degrees=0., steps=10, first=row['first_foot'], seed=563)
        row.update(seed=563, angles=angles(563))
        self.assertFalse(reasons(row, case))
        with self.assertRaises(ValueError):
            reasons(row, case | dict(seed=564))
        rad = np.deg2rad(2.)
        row.update(surface='slope', slope_deg=2., terrain_normal=[-np.sin(rad), 0., np.cos(rad)])
        self.assertTrue(reasons(row, case | dict(degrees=2.)))
        row['terrain_normal'] = [0., 0., 1.]
        with self.assertRaises(ValueError):
            reasons(row, case | dict(degrees=2.))


class SlopeTrainingTests(unittest.TestCase):
    def test_common_mutations_are_centered_on_each_arms_own_parent(self):
        zero = np.zeros(SHAPE)
        warm = np.full(SHAPE, .03)
        a = mutations(zero, 2, np.random.default_rng(17))
        b = mutations(warm, 2, np.random.default_rng(17))
        np.testing.assert_allclose(a, np.array(b) - warm, atol=1e-7)
        np.testing.assert_allclose(np.array(a)[::2], -np.array(a)[1::2])

    def test_cost_counts_failed_search_and_all_parallel_target_checks(self):
        blobs = verified_flat()
        flat = checkpoint(np.zeros(SHAPE), base_id(blobs))
        def trial(blobs, case, candidate):
            passed = bool(np.any(candidate['weights']))
            ticks = 61 if case['steps'] == 10 else 13
            return dict(passed=passed, score=1., trial=dict(completed_ticks=ticks))
        with tempfile.TemporaryDirectory() as tmp, patch('evolution.experiments.slope_transfer.run_training_trial',
                                                          side_effect=trial):
            path = Path(tmp) / 'new'
            result = search(LocalPool(), blobs, flat, FIRST, path, 'flat-checksum')
            self.assertEqual(result['ticks_to_target'], 9 * 13 + 2 * 61)
            self.assertEqual(result['trials'], 11)
            self.assertEqual(json.loads((path / 'candidate.json').read_text())['parent_sha256'], 'flat-checksum')
            with self.assertRaises(FileExistsError):
                search(LocalPool(), blobs, flat, FIRST, path, 'flat-checksum')

    def test_second_slope_requires_independent_first_skill_acceptance(self):
        blobs = verified_flat()
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.run_slope_transfer.search') as train, \
                patch('scripts.run_slope_transfer.evaluate_frozen', return_value={'passed':False}):
            train.return_value = dict(physics_ticks=10)
            result = experiment(LocalPool(), blobs, Path(tmp) / 'new')
            self.assertEqual(train.call_count, 1)
            self.assertIn('second_stage_skipped', result)

    def test_modified_first_skill_cannot_be_inherited_after_acceptance(self):
        blobs = verified_flat()
        def write_candidate(pool, blobs, start, degrees, directory, parent_sha256):
            directory.mkdir()
            (directory / 'candidate.json').write_text(json.dumps(start))
            return dict(physics_ticks=10)
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.run_slope_transfer.search',
                                                          side_effect=write_candidate) as train, \
                patch('scripts.run_slope_transfer.evaluate_frozen',
                      return_value={'passed':True, 'candidate_sha256':'digest-of-earlier-snapshot'}):
            with self.assertRaisesRegex(ValueError, 'accepted first'):
                experiment(LocalPool(), blobs, Path(tmp) / 'new')
            self.assertEqual(train.call_count, 1)
