import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from apps.runtime.experiment_review import decide, review_options
from apps.runtime.missions import _advance, run_mission
from core.interfaces.mission import Objective
from core.memory.missions import MissionJournal, write_json
from core.memory.registry import Registry, sha256


class ExperimentReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.registry = Registry(Path(temp.name)/'registry')

    def mission(self, objective=None):
        objective = objective or Objective(kind='unmodeled', instruction='jump', unmet='missing jump')
        return MissionJournal.create(self.registry, dict(instruction=objective.instruction, objective=objective.model_dump(),
            planner='local', workers=1, max_rounds=3, seed=1, surface='standard', require_approval=True,
            output_root=str(self.registry.root/'episodes')))

    def test_registered_course_pauses_and_rejection_is_terminal(self):
        journal = self.mission(Objective(kind='walk', instruction='向前走一步', steps=1))
        with patch('apps.runtime.missions.train_candidate') as train:
            state = run_mission(journal)
            self.assertEqual((state['status'], state['rounds'][0]['plan']['curriculum']),
                             ('awaiting_approval', 'support_transfer'))
            self.assertEqual(run_mission(journal, resume=True, continue_training=True)['status'], 'awaiting_approval')
            self.assertEqual(run_mission(journal, decision='reject')['status'], 'proposal_rejected')
            self.assertEqual(run_mission(journal, resume=True)['status'], 'proposal_rejected')
            with self.assertRaises(ValueError):
                run_mission(journal, decision='approve')
            train.assert_not_called()

    def test_jump_approval_snapshots_parent_and_recovers_finished_training(self):
        source = self.registry.root/'parent.npy'
        np.save(source, np.zeros((3, 6)), allow_pickle=False)
        digest = sha256(source)
        journal = self.mission()
        run_mission(journal)
        with journal.locked() as (spec, state):
            decide(journal, spec, state, 'approve', jump_parent=source)
            source.unlink()
            parent = state['review']['jump_parent']
            self.assertEqual(sha256(journal.directory/parent['file']), digest)
            obj = Objective.model_validate(spec['objective'])
            for _ in range(2):
                _advance(journal, spec, obj, state, None, False, None)
            self.assertEqual(state['status'], 'training')
            candidate = journal.directory/'round-1/work-saved'
            candidate.mkdir()
            actor = candidate/'actor.npy'
            actor.write_bytes((journal.directory/parent['file']).read_bytes())
            write_json(candidate/'training.json', dict(seed=875101, sha256=digest, parent_sha256=digest))
            with patch('evolution.training.jump.train') as train:
                _advance(journal, spec, obj, state, None, False, None)
                self.assertEqual(state['status'], 'qualifying')
                self.assertEqual(state['rounds'][0]['candidate'], str(candidate))
                state['status'] = 'training'
                actor.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'checkpoint'):
                    _advance(journal, spec, obj, state, None, False, None)
                train.assert_not_called()

    def test_parent_is_only_accepted_for_an_approved_jump(self):
        journal = self.mission(Objective(kind='walk', instruction='向前走一步', steps=1))
        run_mission(journal)
        with self.assertRaisesRegex(ValueError, 'stationary jump'):
            run_mission(journal, decision='approve', jump_parent=Path('unused'))
        self.assertEqual(journal.checkpoint()['status'], 'awaiting_approval')

    def test_jump_decision_preserves_original_goal_and_deadline(self):
        journal = self.mission()
        original = (journal.directory/'request.json').read_bytes()
        state = run_mission(journal)
        self.assertTrue(state['capability_proposal'])
        # The pre-approval workbench saved jump proposals as capability_pending.
        with journal.locked() as (_, legacy):
            legacy.pop('offered_experiment')
            journal.save(legacy, 'capability_pending')
        with journal.locked() as (spec, state):
            self.assertEqual(review_options(spec, state), (True, True))
            self.assertTrue(review_options(spec | dict(instruction='请在原地跳一下，然后站稳',
                objective=Objective(instruction='请在原地跳一下，然后站稳', kind='jump').model_dump()), state)[0])
            for text in ('jump twice', 'jump then turn', '跳过障碍'):
                self.assertEqual(review_options(spec | {'instruction': text}, state), (False, True))
            decide(journal, spec, state, 'approve')
            self.assertEqual(state['review']['deadline'] - state['review']['decided_at'], 3600)
            with self.assertRaises(ValueError):
                decide(journal, spec, state, 'approve')
        with patch('apps.runtime.experiment_review.time.time', return_value=state['review']['deadline'] + 1):
            state = run_mission(journal, resume=True)
        self.assertEqual((state['status'], state['rounds']), ('training_timed_out', []))
        self.assertEqual((journal.directory/'request.json').read_bytes(), original)

    def test_approved_training_is_interrupted_mid_stage_at_deadline(self):
        journal = self.mission()
        run_mission(journal)
        start = time.monotonic()
        with patch('apps.runtime.experiment_review.HOUR', .4):
            state = run_mission(journal, decision='approve')
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual((state['status'], state['stopped_stage']), ('training_timed_out', 'training'))
        self.assertNotIn('evaluation', state['rounds'][0])

    def test_qualified_candidate_must_replay_before_approved_goal_completes(self):
        journal = self.mission(Objective(kind='walk', instruction='向前走一步', steps=1))
        run_mission(journal)
        stages = []

        def advance_stage(j, requests, deadline):
            state = j.checkpoint()
            stages.append(state['status'])
            current = state['rounds'][-1]
            if state['status'] == 'training':
                current['model'] = 'test-pair'
                j.save(state, 'qualifying')
            else:
                from core.memory.missions import write_json
                from core.memory.registry import sha256
                report = j.directory/'test-decision.json'
                write_json(report, dict(passed=True))
                current['evaluation'] = dict(id='test-eval', passed=True, report=str(report), sha256=sha256(report))
                j.save(state, 'evaluated')

        with patch('apps.runtime.missions.isolated_stage', side_effect=advance_stage), \
             patch('apps.runtime.missions.activate', return_value='test-pair') as activate, \
             patch('apps.runtime.missions.attempt', return_value=dict(outcome='passed', reasons=[])) as replay:
            state = run_mission(journal, decision='approve')
        self.assertEqual((stages, state['status']), (['training', 'qualifying'], 'completed'))
        self.assertEqual([a['outcome'] for a in state['attempts']], ['missing', 'passed'])
        self.assertEqual(replay.call_args.args[2].instruction, '向前走一步')
        self.assertEqual(activate.call_args.args[-1], 'test-eval')

    def test_real_jump_rejection_starts_second_round_and_interrupt_is_durable(self):
        journal = self.mission()
        run_mission(journal)

        def stop_second_round(_):
            return len(journal.checkpoint()['rounds']) >= 2

        state = run_mission(journal, decision='approve', requests=stop_second_round)
        self.assertEqual(state['status'], 'interrupted')
        first = state['rounds'][0]
        self.assertTrue((Path(first['candidate'])/'actor.npy').exists())
        self.assertFalse(first['evaluation']['passed'])
        self.assertEqual(state['attempts'][0]['outcome'], 'unsupported')
        self.assertIsNone(self.registry.active_id())

    @unittest.skipUnless(os.environ.get('DISPLAY'), 'needs Tk')
    def test_desktop_buttons_decide_the_selected_history_record(self):
        from apps.workbench.desktop import Workbench, create_root
        from tests.test_workbench import wait_until
        first, second = self.mission(), self.mission()
        for journal in (first, second):
            run_mission(journal)
        root = create_root()
        self.addCleanup(root.destroy)
        app = Workbench(root, self.registry.root, ['--registry', str(self.registry.root), '--planner', 'local'])
        app.history.current(next(i for i, (p, _) in enumerate(app.history_records, 1) if p == first.directory))
        app.show_proposal()
        root.update()
        self.assertTrue(app.approve.winfo_ismapped() and app.reject.winfo_ismapped())
        app.reject.invoke()
        wait_until(lambda: (root.update() or app.session is None))
        self.assertEqual(first.checkpoint()['status'], 'proposal_rejected')
        self.assertEqual(second.checkpoint()['status'], 'awaiting_approval')
        app.history.current(next(i for i, (p, _) in enumerate(app.history_records, 1) if p == second.directory))
        app.show_proposal()
        app.approve.invoke()
        wait_until(lambda: (root.update() or second.checkpoint()['status'] == 'training'))
        app.interrupt()
        wait_until(lambda: (root.update() or app.session is None))
        self.assertEqual(second.checkpoint()['status'], 'interrupted')
