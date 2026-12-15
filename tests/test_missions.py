import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pydantic import SecretStr, ValidationError

from apps.brain_service.codex_backend import CodexBrainService, CodexConfig
from apps.brain_service.service import BrainConfig, BrainService
from apps.evolution_service.motor import Proposal, propose_experiment, receive_defect, train_candidate
from apps.runtime.missions import limits, run_mission
from core.evaluator.mission import episode_verdict
from core.interfaces.brain import BrainRequest, Goal
from core.interfaces.mission import Objective, check_interpretation
from core.memory.missions import MissionJournal, write_json
from core.memory.registry import Registry, sha256
from apps.runtime.tasks import execute_goal
from simulation.mujoco_env import MujocoEnv


def objective(text='向前走十步', **update):
    return Objective.model_validate(dict(instruction=text, kind='walk', steps=10) | update)


class BrainObjectiveTests(unittest.TestCase):
    def test_both_transports_return_unabridged_objective_without_capability_filter(self):
        obj = objective()
        req = BrainRequest(instruction=obj.instruction, state=MujocoEnv('planning').last_verified_sample.state)
        raw = obj.model_dump_json()
        with patch('apps.brain_service.codex_backend.invoke',return_value=raw.encode()) as invoke:
            self.assertEqual(CodexBrainService(Mock()).interpret(req), obj)
            self.assertIs(invoke.call_args.args[-1],Objective)
        http = BrainService(BrainConfig(endpoint='https://example.invalid',model='sim',api_key=SecretStr('test')))
        with patch('urllib.request.OpenerDirector.open', return_value=io.BytesIO(
                json.dumps({'choices':[{'message':{'content':raw}}]}).encode())):
            self.assertEqual(http.interpret(req), obj)
        for text, count in [('走十步',10),('走12步',12),('走两百一十步',210),('walk 17 steps',17)]:
            self.assertEqual(check_interpretation(objective(text,steps=count),text).steps,count)
            with self.assertRaises(ValueError):
                check_interpretation(objective(text,steps=1),text)
        with self.assertRaises(ValueError):
            check_interpretation(Objective(instruction='向前走十步',kind='stop'),'向前走十步')
        for text in ('拿起杯子','跳舞然后停下'):
            with self.assertRaises(ValueError):
                check_interpretation(Objective(instruction=text,kind='stop'),text)
        with self.assertRaises(ValueError):
            check_interpretation(obj,'另一项任务')
        text='左脚先迈，每一步七厘米，向前走三步'
        prescribed=objective(text,steps=3,first_foot='left',stride_cm=7.)
        self.assertEqual(check_interpretation(prescribed,text),prescribed)
        for change in ({'stride_cm':8.},{'first_foot':'right'}):
            with self.assertRaises(ValueError):
                check_interpretation(Objective.model_validate(prescribed.model_dump() | change),text)
        with self.assertRaises(ValidationError):
            Objective.model_validate(obj.model_dump() | {'motor_targets':[0]*12})

    def test_unrepresented_constraints_are_durable_gaps(self):
        for ob in (objective(steps=21),objective(stride_cm=0.5),objective(duration_s=2.),
                   Objective(instruction='拿起杯子',kind='unmodeled',unmet='no grasp primitive')):
            self.assertTrue(limits(ob,'standard'))
        self.assertIsNone(limits(objective(),'uneven'))


class EvolverMissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.registry = Registry(self.root/'records')

    def create(self, obj, *, budget=2, **opts):
        return MissionJournal.create(self.registry, dict(instruction=obj.instruction if obj else '向前走十步',
            objective=obj.model_dump() if obj else None, source='explicit', brain_error='unavailable',
            planner='local', workers=1, max_rounds=budget, seed=1, surface='standard',
            output_root=str(self.root/'episodes')) | opts)

    def test_unknown_is_sent_to_evolver_no_spurious_motion_or_completion(self):
        ob = Objective(kind='unmodeled',instruction='拿起杯子',unmet='grasping capability missing')
        j = self.create(ob)
        with patch('apps.runtime.missions.execute_goal') as motion, patch('apps.runtime.missions.train_candidate') as fit:
            s = run_mission(j)
            self.assertFalse(motion.called or fit.called)
        self.assertEqual((s['status'],s['defects'][0]['instruction']),('capability_pending','拿起杯子'))
        self.assertEqual(s['capability_proposal']['measured_outcome'],'拿起杯子')
        self.assertEqual(self.registry.history()[-1]['kind'],'evolver_defect')

    def test_real_fallback_is_a_stop_and_does_not_satisfy_walking(self):
        journal = self.create(None,budget=0)
        s = run_mission(journal)
        self.assertEqual((s['status'],len(s['rounds'])),('brain_unavailable',0))
        evidence = json.loads(Path(s['attempts'][0]['evidence']).read_bytes())
        path = Path(evidence['fallback_episode'])
        self.assertEqual(json.loads((path/'run.json').read_bytes())['control']['action'],'stop')
        s = run_mission(journal,resume=True,interpret_again=lambda _: objective())
        self.assertEqual(s['status'],'budget_exhausted')
        self.assertEqual(s['recovered_objective']['steps'],10)
        self.assertEqual(len(s['attempts']),2)

    def test_failure_train_reject_then_accept_and_replay_the_same_objective(self):
        journal = self.create(objective())
        def evaluation(registry, kind, model, surface, directory, workers):
            directory.mkdir(parents=True)
            path=directory/'decision.json'
            passed = model == 'second'
            if passed:
                write_json(path,dict(passed=True))
            else:
                write_json(path,dict(passed=False,failures=[dict(seed=23,reasons=['step 2 left: lift or support failed'])]))
                write_json(directory/'trials.json',[dict(seed=23,phases=[],failure='support failure')])
            return dict(id=model,passed=passed,report=str(path),sha256=sha256(path))
        failed=dict(outcome='failed',reasons=['landing 0.0900 m, requested 0.0800 m'],
                    failed_phase=dict(side='left',index=2),release=dict(stride=.09))
        with patch('apps.runtime.missions.attempt', side_effect=[failed,dict(outcome='passed',reasons=[])]) as motion, \
             patch('apps.runtime.missions.train_candidate',return_value=self.root/'candidate') as fit, \
             patch('apps.runtime.missions.register_candidate',side_effect=['first','second']), \
             patch('apps.runtime.missions.qualify',side_effect=evaluation), \
             patch('apps.runtime.missions.activate',return_value=9) as activate:
            s=run_mission(journal)
            again=run_mission(journal,resume=True)
        self.assertEqual(s,again)
        self.assertEqual([c.args[2] for c in motion.call_args_list],[objective(),objective()])
        self.assertEqual([c.args[0] for c in fit.call_args_list],[objective(),objective()])
        self.assertEqual([r['evaluation']['passed'] for r in s['rounds']],[False,True])
        self.assertEqual([a['outcome'] for a in s['attempts']],['failed','passed'])
        self.assertEqual(activate.call_count,1)
        self.assertEqual(s['status'],'completed')

    def test_budget_resume_and_recovery_of_accepted_but_not_replayed_mission(self):
        j = self.create(objective(), budget=0)
        self.assertEqual(run_mission(j)['status'],'budget_exhausted')
        decision = self.root/'decision.json'
        write_json(decision,dict(passed=True))
        ev = dict(id='qualified', passed=True, report=str(decision), sha256=sha256(decision))
        with patch('apps.runtime.missions.train_candidate',return_value=self.root/'candidate') as fit, \
             patch('apps.runtime.missions.register_candidate',return_value='pair'), \
             patch('apps.runtime.missions.qualify',return_value=ev) as assess, \
             patch('apps.runtime.missions.activate',side_effect=OSError('temporary release lock failure')):
            s = run_mission(j,additional_rounds=1,resume=True)
        self.assertEqual((s['status'],s['blocked_stage'],fit.call_count,assess.call_count),('blocked','evaluated',1,1))
        (j.directory/'state.json').write_text('{')  # interrupted write of the human-readable mirror
        with patch('apps.runtime.missions.qualify') as assess, patch('apps.runtime.missions.train_candidate') as fit, \
             patch('apps.runtime.missions.activate',return_value=21), \
             patch('apps.runtime.missions.attempt',return_value=dict(outcome='passed',reasons=[])):
            self.assertEqual(run_mission(j,resume=True)['status'],'completed')
            self.assertFalse(assess.called or fit.called)

    def test_interrupted_task_never_enters_evolution_or_restarts(self):
        j = self.create(objective())
        with patch('apps.runtime.missions.attempt',return_value=dict(outcome='interrupted',reasons=['operator'])) as motion, \
             patch('apps.runtime.missions.train_candidate') as fit:
            self.assertEqual(run_mission(j)['status'],'interrupted')
            self.assertEqual(run_mission(j,resume=True)['status'],'interrupted')
            self.assertEqual(motion.call_count,1)
            self.assertFalse(fit.called)

    def test_reject_changed_original_and_changed_measured_attempt(self):
        j = self.create(objective(), budget=0)
        run_mission(j)
        path=j.directory/'attempt-1.json'
        evidence=path.read_bytes()
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'attempt was modified'):
            run_mission(j)
        path.write_bytes(evidence)
        (j.directory/'request.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'original'):
            run_mission(j)

    def test_planner_failure_is_resumable_without_silent_provider_substitution(self):
        j = self.create(objective(),planner='codex')
        s=run_mission(j,config=None)
        self.assertEqual(s['status'],'planner_unavailable')
        diagnostic, = s['diagnostics']
        self.assertEqual((diagnostic['stage'], diagnostic['round']), ('planning', 1))
        self.assertIn('缺少实验规划所需的 Codex 配置', diagnostic['reason'])
        with patch('apps.runtime.missions.propose_experiment',return_value=Proposal(curriculum='support_transfer',reason='missing')), \
             patch('apps.runtime.missions.train_candidate',side_effect=KeyboardInterrupt):
            resumed = run_mission(j,resume=True)
            self.assertEqual(resumed['status'],'interrupted')
            self.assertEqual(resumed['diagnostics'], [diagnostic])
            self.assertEqual(len(resumed['rounds']), 1)

    def test_failed_proposal_retry_keeps_cause_after_success(self):
        ob = Objective(instruction='抬手转一转', kind='unmodeled', unmet='尚无上肢旋转技能')
        j = self.create(ob)
        with patch('apps.runtime.missions.propose_capability', side_effect=ValueError('private-test-content')):
            first = run_mission(j)
        self.assertEqual(first['capability_planner_error'], 'ValueError')
        self.assertEqual(first['diagnostics'][0]['stage'], 'capability_review')
        recovered = run_mission(j, resume=True)
        self.assertNotIn('capability_planner_error', recovered)
        self.assertIn('capability_proposal', recovered)
        self.assertEqual(recovered['diagnostics'], first['diagnostics'])
        self.assertNotIn('private-test-content', (j.directory/'state.json').read_text())

    def test_reproduced_candidate_uses_its_original_rejection_not_the_latest_failure(self):
        j = self.create(objective(), budget=3)
        def evaluate(registry, kind, model, surface, directory, workers):
            directory.mkdir(parents=True)
            path = directory/'decision.json'
            trials = directory/'trials.json'
            write_json(trials, [dict(seed=11, phases=[], failure=None)])
            write_json(path, dict(passed=False, trials_sha256=sha256(trials),
                                  failures=[dict(seed=11, reasons=[f'failure in {model}'])]))
            return dict(id=model, passed=False, report=str(path), sha256=sha256(path))
        with patch('apps.runtime.missions.train_candidate', return_value=self.root/'candidate'), \
             patch('apps.runtime.missions.register_candidate', side_effect=['first', 'second', 'first']), \
             patch('apps.runtime.missions.qualify', side_effect=evaluate) as assess:
            state = run_mission(j)
        last = state['defects'][-1]
        self.assertEqual(assess.call_count, 2)
        self.assertEqual(state['rounds'][2]['previous_rejection'], 'first')
        self.assertEqual(last['evidence'], state['rounds'][0]['evaluation']['report'])
        self.assertIn('failure in first', last['reasons'])
        self.assertNotIn('failure in second', last['reasons'])

    def test_changed_trial_file_cannot_supply_a_failure_measurement(self):
        j = self.create(objective())
        def evaluate(registry, kind, model, surface, directory, workers):
            directory.mkdir(parents=True)
            path = directory/'decision.json'
            trials = directory/'trials.json'
            write_json(trials, [dict(seed=11, phases=[], failure=None)])
            write_json(path, dict(passed=False, trials_sha256=sha256(trials),
                                  failures=[dict(seed=11, reasons=['missed step'])]))
            write_json(trials, [])
            return dict(id='decision', passed=False, report=str(path), sha256=sha256(path))
        with patch('apps.runtime.missions.train_candidate', return_value=self.root/'candidate'), \
             patch('apps.runtime.missions.register_candidate', return_value='candidate'), \
             patch('apps.runtime.missions.qualify', side_effect=evaluate):
            state = run_mission(j)
        self.assertEqual((state['status'], len(state['defects'])), ('blocked', 1))
        self.assertIn('验收明细', state['diagnostics'][-1]['reason'])

    def test_local_and_codex_proposals_are_bounded_and_use_actual_phase(self):
        ob=objective()
        phase=dict(side='left',index=2,flights=[dict(peak_m=.018,lead_m=.088)])
        defect=receive_defect(ob,'uneven',dict(outcome='failed',reasons=['step 2 left: lift or landing failed']),
                              'attempt-1.json',phase)
        p=propose_experiment(ob,defect,[],'local',None)
        self.assertEqual(p.curriculum,'clearance')
        self.assertNotEqual(propose_experiment(ob,defect,['clearance'],'local',None).curriculum,'clearance')
        with patch('evolution.training.footsteps.train_pair') as fit:
            train_candidate(ob,p,defect,self.root/'a',self.registry,2,1)
            self.assertEqual(fit.call_args.kwargs['damping'],(1.4,4.))
        config=CodexConfig(executable=Path('/unused'),model='test')
        with patch('apps.brain_service.codex_backend.invoke',return_value=Proposal(
                curriculum='contact',reason='incompatible').model_dump_json().encode()):
            with self.assertRaisesRegex(ValueError,'incompatible'):
                propose_experiment(ob,defect,[],'codex',config)

    def test_episode_verification_checks_physics_and_native_emergency(self):
        path=execute_goal(Goal(goal='stop',skill='stop',max_duration=1.),self.registry,self.root/'episodes')
        self.assertEqual(episode_verdict(path,Objective(instruction='停住',kind='stop'))[0],'passed')
        self.assertEqual(episode_verdict(path,Objective(instruction='站立',kind='stand'))[0],'failed')
        p=path/'states.jsonl'
        p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'checksum'):
            episode_verdict(path,Objective(instruction='站立',kind='stand'))
        j=self.create(Objective(instruction='急停',kind='emergency_stop'))
        s=run_mission(j)
        self.assertEqual((s['status'],s['rounds']),('completed',[]))

    def test_legacy_evolution_uses_standing_and_paired_march_trainers(self):
        stand = Objective(instruction='站立两秒', kind='stand', duration_s=2.)
        d = dict(reasons=['standing contact failure'], evidence='recorded-episode', surface='standard')
        with patch('apps.evolution_service.service.execute',return_value=self.root/'candidate') as fit:
            path=train_candidate(stand,Proposal(curriculum='contact',reason='contact'),d,self.root/'fit',
                                 self.registry,2,1)
            self.assertEqual((path,fit.call_args.args[0].curriculum),(self.root/'candidate','contact'))
        march=Objective(instruction='原地踏步后停稳',kind='step_in_place',duration_s=8.)
        with patch('scripts.train_step_stop.main') as brake:
            directory=train_candidate(march,Proposal(curriculum='march_brake',reason='braking'),d,self.root/'march',
                                      self.registry,2,1)
            self.assertTrue((directory/'gait.pt').is_file())
            self.assertEqual(brake.call_args.args[0][0],str(directory/'gait.pt'))

    def test_operator_request_during_qualification_prevents_activation_and_replay(self):
        from apps.runtime.stepping import StopRequests
        j=self.create(objective())
        stop = StopRequests()
        def qualification(*args):
            stop.request_emergency()
            return dict(id='x',passed=True,report='unused',sha256='')
        with patch('apps.runtime.missions.train_candidate',return_value=self.root/'candidate'), \
             patch('apps.runtime.missions.register_candidate',return_value='candidate'), \
             patch('apps.runtime.missions.qualify',side_effect=qualification), patch('apps.runtime.missions.activate') as activate:
            s=run_mission(j,requests=stop)
        self.assertEqual((s['status'],len(s['attempts'])),('interrupted',1))
        self.assertFalse(activate.called)

    def test_continuous_mode_can_train_beyond_three_rounds_then_replay(self):
        j = self.create(objective(), budget=0)
        self.assertEqual(run_mission(j)['status'],'budget_exhausted')
        ids=iter(['a','b','c','d'])
        def evaluation(registry, kind, model, surface, directory, workers):
            directory.mkdir(parents=True)
            path=directory/'decision.json'
            passed=model=='d'
            write_json(path,dict(passed=passed,failures=[] if passed else [dict(seed=1,reasons=['landing inconsistent'])]))
            write_json(directory/'trials.json',[dict(seed=1,phases=[],failure='landing')])
            return dict(id=model,passed=passed,report=str(path),sha256=sha256(path))
        with patch('apps.runtime.missions.train_candidate',return_value=self.root/'candidate'), \
             patch('apps.runtime.missions.register_candidate',side_effect=lambda *a: next(ids)), \
             patch('apps.runtime.missions.qualify',side_effect=evaluation), \
             patch('apps.runtime.missions.activate',return_value=1), \
             patch('apps.runtime.missions.attempt',return_value=dict(outcome='passed',reasons=[])):
            s=run_mission(j,resume=True,continue_training=True)
        self.assertEqual((s['status'],len(s['rounds']),len(s['attempts'])),('completed',4,2))
        self.assertEqual(s['rounds'][-1]['curriculum_revision'],1)

    def test_all_exhausted_curricula_trigger_a_new_design_proposal(self):
        from apps.evolution_service.motor import CurriculumExhausted, TRANSFERS
        completed=['support_transfer','clearance','placement']*len(TRANSFERS)
        with self.assertRaises(CurriculumExhausted):
            propose_experiment(objective(),dict(reasons=['no qualifying stance']),completed,'local',None)
