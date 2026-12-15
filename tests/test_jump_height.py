import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from apps.runtime.experiment_review import jump_request
from apps.workbench.evidence import evaluation_text
from apps.workbench.records import objective_text
from core.evaluator.jump import QUALIFICATION_SEEDS, qualify, verdict
from core.interfaces.mission import Objective, check_interpretation, requested_jump_height, single_jump
from core.memory.registry import sha256
from evolution.training.jump import train
from evolution.training.jump_height import DEVELOPMENT_SEEDS, candidate_rank, search
from simulation.jump import PhaseJumpActor
from tests.test_jump_experiment import measured


class JumpHeightTests(unittest.TestCase):
    def test_height_is_preserved_in_meters_and_different_constraints_do_not_match(self):
        for text in ('下一轮训练跳跃高度至少要有0.25米', '原地跳高至少25厘米，然后站稳',
                     '原地跳跃高度不低于二十五公分', 'jump in place at least 250 mm high'):
            self.assertEqual(requested_jump_height(text), .25)
            obj = Objective(kind='jump', instruction=text)
            checked = check_interpretation(obj, text)
            self.assertEqual(checked.min_clearance_m, .25)
            self.assertIn('足底离地至少 25 厘米', objective_text({'objective': checked.model_dump()}, {}))
            self.assertTrue(jump_request(dict(instruction=text, surface='standard'), obj.model_dump()))
            wrong = obj.model_copy(update={'min_clearance_m': .025})
            self.assertFalse(jump_request(dict(instruction=text, surface='standard'), wrong.model_dump()))
            with self.assertRaisesRegex(ValueError, 'height'):
                check_interpretation(wrong, text)
        for text in ('原地跳高不超过25厘米', 'jump at least 25 cm forward', '跳高至少25厘米再向左转',
                     '跳过25厘米的障碍物', '原地跳高至少0米', '跳高至少25厘米，连续跳五次'):
            self.assertFalse(single_jump(text))
        with self.assertRaises(ValueError):
            Objective(kind='walk', steps=1, instruction='walk one step', min_clearance_m=.25)

    def test_threshold_is_inclusive_and_independent_of_other_gates(self):
        row = measured() | dict(clearance_m=.25)
        self.assertFalse(verdict(row, .25))
        for changes in (dict(clearance_m=np.nextafter(.25, 0.)), dict(clearance_m=float('nan')),
                        dict(quiet_ticks=999), dict(safety_trip=True), dict(corrective_step=True),
                        dict(flights=0), dict(drift_m=np.nextafter(.05, 1.))):
            self.assertTrue(verdict(row | changes, .25))
        for threshold in (0., -.1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                verdict(row, threshold)
        self.assertTrue(verdict(measured() | dict(clearance_m=.004), .003))
        self.assertGreater(candidate_rank(measured(), .25), candidate_rank(row | dict(safety_trip=True), .25))

    def test_one_short_holdout_rejects_the_frozen_network_and_shows_actual_heights(self):
        with TemporaryDirectory() as folder:
            root = Path(folder); actor = root/'actor.npy'
            np.save(actor, np.zeros(PhaseJumpActor.SHAPE))
            def rollout(_, seed):
                return measured(seed) | dict(clearance_m=.249 if seed == QUALIFICATION_SEEDS[1] else .251)
            with patch('core.evaluator.jump.trial', side_effect=rollout):
                decision = qualify(actor, sha256(actor), root/'evaluations', .25)
            report = json.loads(Path(decision['report']).read_bytes())
            self.assertEqual((decision['passed'], report['passed_trials'], report['min_clearance_m']), (False,2,.25))
            self.assertEqual([r['seed'] for r in report['trials']], list(QUALIFICATION_SEEDS))
            self.assertIn('24.90–25.10 厘米', evaluation_text(decision,None))
            self.assertIn('要求至少 25 厘米', evaluation_text(decision,None))

    def test_short_search_uses_real_parent_and_recovers_generation_and_rng(self):
        def measurement(actor, seed):
            return measured(seed) | dict(clearance_m=.006 + .001*np.tanh(actor.weights.sum()))
        with TemporaryDirectory() as tmp, patch('evolution.training.jump_height.ProcessPoolExecutor') as pool:
            pool.return_value.__enter__.return_value.map.side_effect = map
            root = Path(tmp); parent = root/'parent.npy'; np.save(parent,np.zeros(PhaseJumpActor.SHAPE))
            digest = sha256(parent)
            options = dict(seed=73, min_clearance_m=.25, generations=3, population=4, workers=1)
            with patch('evolution.training.jump_height.trial', side_effect=measurement):
                reference = search(root/'reference', parent, digest, **options)
            calls = 0
            def interrupted(actor, seed):
                nonlocal calls
                calls += 1
                if calls == 7:
                    raise RuntimeError('interrupted during second generation')
                return measurement(actor, seed)
            with patch('evolution.training.jump_height.trial', side_effect=interrupted), self.assertRaises(RuntimeError):
                search(root/'resumed', parent, digest, **options)
            checkpoint = json.loads((root/'resumed/checkpoint.json').read_bytes())
            self.assertEqual(checkpoint['generation'], 1)
            legacy = shutil.copytree(root/'resumed', root/'legacy')
            for branch in ('stable', 'high'):
                checkpoint[branch]['measurement'].pop('first_body_contact_step')
            checkpoint['high']['measurement']['clearance_m'] = .25
            (legacy/'checkpoint.json').write_text(json.dumps(checkpoint))
            with patch('evolution.training.jump_height.trial', side_effect=measurement) as replay:
                search(legacy, parent, digest, **options)
                self.assertEqual(replay.call_count, 10)
            self.assertEqual((reference/'training.json').read_bytes(), (legacy/'training.json').read_bytes())
            with self.assertRaisesRegex(ValueError, 'another experiment'):
                search(root/'resumed',parent,digest,**(options | dict(min_clearance_m=.15)))
            with patch('evolution.training.jump_height.trial', side_effect=measurement) as roll:
                resumed = search(root/'resumed', parent, digest, **options)
                self.assertEqual(roll.call_count,8)
                search(resumed, parent, digest, **options)
                self.assertEqual(roll.call_count,8)
            self.assertEqual((reference/'training.json').read_bytes(),(resumed/'training.json').read_bytes())
            self.assertEqual(sha256(reference/'actor.npy'),sha256(resumed/'actor.npy'))
            self.assertEqual(digest,sha256(parent))
            with patch('evolution.training.jump_height.search', return_value=root/'new') as opt:
                self.assertEqual(train(root/'new', 73, parent, parent_sha256=digest, min_clearance_m=.25, workers=2), root/'new')
                opt.assert_called_once_with(root/'new', parent, digest, 73, .25, workers=2,
                                            development_seeds=DEVELOPMENT_SEEDS)

    def test_development_pitches_can_reject_a_fragile_training_improvement(self):
        def rollout(actor, seed):
            if not actor.weights.any():
                return measured(seed) | dict(clearance_m=.006)
            return measured(seed) | dict(clearance_m=.255, safety_trip=(seed == DEVELOPMENT_SEEDS[1]))
        with TemporaryDirectory() as tmp, patch('evolution.training.jump_height.ProcessPoolExecutor') as pool, \
                patch('evolution.training.jump_height.trial', side_effect=rollout):
            pool.return_value.__enter__.return_value.map.side_effect = map
            root = Path(tmp); parent = root/'parent.npy'; np.save(parent, np.zeros(PhaseJumpActor.SHAPE))
            path = search(root/'search', parent, sha256(parent), 73, .25, generations=2, population=4,
                          workers=1, development_seeds=DEVELOPMENT_SEEDS)
            evidence = json.loads((path/'training.json').read_bytes())
            self.assertEqual(sha256(path/'actor.npy'), sha256(parent))
            self.assertEqual((evidence['selected_index'], evidence['highest_observed']['clearance_m']), (0,.255))
            for rows in evidence['selection_trials']:
                self.assertEqual([r['seed'] for r in rows], [73, *DEVELOPMENT_SEEDS])
            with self.assertRaisesRegex(ValueError, 'distinct'):
                search(root/'invalid', parent, sha256(parent), QUALIFICATION_SEEDS[0], .25)


if __name__ == '__main__':
    unittest.main()
