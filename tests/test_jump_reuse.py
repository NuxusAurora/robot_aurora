import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from apps.runtime.jumps import accepted_jump, reuse_before_training
from apps.runtime.missions import run_mission
from apps.workbench.records import proposal_sections
from core.evaluator.jump import qualify
from core.interfaces.mission import Objective
from core.memory.missions import MissionJournal, write_json
from core.memory.registry import Registry, sha256
from tests.test_jump_experiment import measured


class JumpReuseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.registry = Registry(self.root/'memory')

    def new(self, text='jump', *, registry=None, kind='jump', surface='standard', round_limit=None, **fields):
        objective = Objective(instruction=text, kind=kind, **fields)
        return MissionJournal.create(registry or self.registry, dict(instruction=text, objective=objective.model_dump(),
            planner='local', workers=1, max_rounds=3 if round_limit is None else round_limit,
            explicit_round_limit=round_limit is not None, seed=73109, surface=surface, require_approval=True,
            output_root=str(self.root/'episodes')))

    def completed_experiment(self, height=None):
        source = self.new() if height is None else self.new(f'jump at least {height:g} m', min_clearance_m=height)
        directory = source.directory/'round-1'
        candidate = directory/'work-example'
        candidate.mkdir(parents=True)
        actor = candidate/'actor.npy'
        np.save(actor, np.zeros((3, 6)), allow_pickle=False)
        digest = sha256(actor)
        def physical(seed):
            return measured(seed) | ({'clearance_m': height} if height else {})
        with patch('core.evaluator.jump.trial', side_effect=lambda actor, seed: physical(seed)):
            evaluation = qualify(actor, digest, directory/'evaluations', height)
        attempt = source.directory/'attempt-1.json'
        write_json(attempt, dict(model=digest, outcome='passed', reasons=[], measurements=physical(73109),
                                 **({'min_clearance_m': height} if height else {})))
        state = source.checkpoint()
        state.update(experiment='jump_in_place', review=dict(decision='approve'),
                     rounds=[dict(number=1, model=digest, candidate=str(candidate), evaluation=evaluation)],
                     attempts=[dict(outcome='passed', evidence=str(attempt), sha256=sha256(attempt), release=None)])
        source.save(state, 'completed')
        return source, actor, evaluation, attempt

    def test_tall_goal_uses_low_jump_only_as_a_training_parent_and_honors_one_round(self):
        from apps.runtime.missions import _advance
        _, old, _, _ = self.completed_experiment()
        journal = self.new('下一轮训练跳跃高度至少要有0.25米', min_clearance_m=.25, round_limit=1)
        with patch('simulation.jump.trial') as motion:
            state = run_mission(journal)
            self.assertEqual(state['status'], 'awaiting_approval')
            self.assertIn('0.25 米', state['capability_proposal']['measured_outcome'])
            self.assertIsNone(accepted_jump(journal))

            def stage(journal, requests, deadline):
                spec = journal.original_request()
                _advance(journal, spec, Objective.model_validate(spec['objective']), journal.checkpoint(), None, False, None)
            with patch('apps.runtime.missions.isolated_stage', side_effect=stage), \
                    patch('evolution.training.jump.trial', side_effect=lambda _, seed: measured(seed)), \
                    patch('core.evaluator.jump.trial', side_effect=lambda _, seed: measured(seed)):
                state = run_mission(journal, decision='approve')
            motion.assert_not_called()
        self.assertEqual((state['status'], len(state['rounds'])), ('budget_exhausted', 1))
        manifest = json.loads((Path(state['rounds'][0]['candidate'])/'training.json').read_bytes())
        report = json.loads(Path(state['rounds'][0]['evaluation']['report']).read_bytes())
        self.assertEqual((manifest['min_clearance_m'], manifest['parent_sha256']), (.25, sha256(old)))
        self.assertEqual((report['passed_trials'], report['min_clearance_m'], report['passed']), (0,.25,False))

    def test_newer_low_jump_cannot_mask_an_older_qualified_height_and_replay_must_meet_target(self):
        tall, _, _, _ = self.completed_experiment(.30)
        self.completed_experiment()
        journal = self.new('jump at least 25 cm', min_clearance_m=.25)
        self.assertEqual(accepted_jump(journal)['reused_from']['mission'], tall.id)
        with patch('simulation.jump.trial', return_value=measured(73109) | {'clearance_m': .249}):
            state = run_mission(journal)
        self.assertEqual((state['status'], state['attempts'][0]['outcome']), ('awaiting_approval','failed'))
        self.assertIn('0.25 米', state['defects'][0]['reasons'][0])

    def test_legacy_qualification_cannot_certify_an_explicit_height(self):
        from apps.runtime.jumps import replay_jump
        _, actor, evaluation, _ = self.completed_experiment(.30)
        report = Path(evaluation['report'])
        old_format = json.loads(report.read_bytes())
        old_format.pop('min_clearance_m')
        write_json(report, old_format)
        candidate = dict(candidate=str(actor.parent), model=sha256(actor), evaluation=evaluation | {'sha256':sha256(report)})
        with patch('simulation.jump.trial') as motion, self.assertRaisesRegex(ValueError, 'independent qualification'):
            replay_jump(candidate, 73109, False, None, .25)
        motion.assert_not_called()

    def test_new_commands_execute_once_in_the_viewer_with_no_evolver(self):
        source, actor, _, _ = self.completed_experiment()
        viewer = object()
        requests = lambda _: False
        for text, kind, fields in [('jump', 'jump', {}), ('请在原地跳一下，然后站稳', 'jump', {}),
                                    ('原地跳一下', 'unmodeled', {'unmet': '缺少原地跳跃能力'})]:
            journal = self.new(text, kind=kind, **fields)
            with patch('simulation.jump.trial', return_value=measured(73109)) as motion, \
                    patch('evolution.training.jump.train') as train:
                state = run_mission(journal, viewer=viewer, requests=requests)
                self.assertEqual((state['status'], state['rounds'], state['defects']), ('completed', [], []))
                motion.assert_called_once()
                self.assertEqual(motion.call_args.args[1:], (73109, viewer, requests))
                train.assert_not_called()
            self.assertEqual(len(state['attempts']), 1)
            release = state['attempts'][0]['release']
            self.assertEqual((release['mission'], release['model']), (source.id, sha256(actor)))
            self.assertEqual(accepted_jump(journal)['reused_from'], release)
            self.assertIn('训练 0 轮', dict(proposal_sections(journal.original_request(), state))['当前进展'])

    def test_scope_and_registry_isolation(self):
        self.completed_experiment()
        other = self.new(registry=Registry(self.root/'other'))
        with patch('simulation.jump.trial') as motion:
            self.assertEqual(run_mission(other)['status'], 'awaiting_approval')
            for journal in (self.new(surface='low-friction'), self.new(duration_s=3),
                            self.new('jump twice', kind='unmodeled', unmet='repeat')):
                state = run_mission(journal)
                self.assertEqual(state['attempts'][0]['outcome'], 'unsupported')
                self.assertNotEqual(state.get('offered_experiment'), 'jump_in_place')
            motion.assert_not_called()

    def test_archive_checksums_and_physical_verdict_gate_motion(self):
        _, actor, evaluation, original = self.completed_experiment()
        report = Path(evaluation['report'])
        with patch('simulation.jump.trial') as motion:
            for path in (actor, report, original):
                saved = path.read_bytes()
                path.write_bytes(saved + b'changed')
                self.assertEqual(run_mission(self.new())['status'], 'blocked')
                path.write_bytes(saved)
            # Even a consistent checksum cannot turn a rejected physical trial into a passing one.
            source = MissionJournal(self.registry, accepted_jump(self.new())['reused_from']['mission'])
            state = source.checkpoint()
            evidence = json.loads(report.read_bytes())
            evidence['trials'][0]['quiet_ticks'] = 999
            write_json(report, evidence)
            state['rounds'][0]['evaluation']['sha256'] = sha256(report)
            source.save(state, 'completed')
            self.assertEqual(run_mission(self.new())['status'], 'blocked')
            motion.assert_not_called()

    def test_incomplete_or_rejected_experiments_do_not_supply_a_skill(self):
        source, _, _, _ = self.completed_experiment()
        state = source.checkpoint()
        for status in ('qualifying', 'evaluated', 'interrupted', 'training_timed_out', 'proposal_rejected'):
            source.save(state, status)
            self.assertIsNone(accepted_jump(self.new()))

    def test_in_flight_job_can_reuse_at_a_round_boundary(self):
        waiting = self.new()
        self.assertEqual(run_mission(waiting)['status'], 'awaiting_approval')
        source, _, _, _ = self.completed_experiment()
        def stage(journal, requests, deadline):
            from apps.runtime.missions import _advance
            spec = journal.original_request()
            state = journal.checkpoint()
            _advance(journal, spec, Objective.model_validate(spec['objective']), state, None, False, None)
        with patch('apps.runtime.missions.isolated_stage', side_effect=stage), \
                patch('evolution.training.jump.train') as train, \
                patch('simulation.jump.trial', return_value=measured(73109)) as motion:
            state = run_mission(waiting, decision='approve')
            self.assertEqual(state['status'], 'completed')
            self.assertEqual(state['rounds'][0]['reused_from']['mission'], source.id)
            self.assertIn('第 1 轮 · 复用已验收技能', dict(proposal_sections(waiting.original_request(), state)))
            self.assertEqual(accepted_jump(waiting)['reused_from']['mission'], source.id)
            self.assertFalse(list((waiting.directory/'round-1').glob('work-*')))
            train.assert_not_called()
            motion.assert_called_once()

    def test_failed_reuse_is_not_retried_as_a_new_skill_and_interrupt_is_terminal(self):
        self.completed_experiment()
        journal = self.new()
        with patch('simulation.jump.trial', return_value=measured(73109) | {'flights': 0}):
            state = run_mission(journal)
        self.assertEqual(state['status'], 'awaiting_approval')
        self.assertFalse(state['defects'][0]['different_stride'])
        state.update(review={'decision': 'approve'}, rounds=[{'number': 1}])
        self.assertFalse(reuse_before_training(journal, journal.original_request(), state))
        with patch('simulation.jump.trial', return_value=measured(73109) | {'interrupted': True}):
            self.assertEqual(run_mission(self.new())['status'], 'interrupted')
