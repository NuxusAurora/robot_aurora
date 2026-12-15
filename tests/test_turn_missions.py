import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from apps.evolution_service.motor import CurriculumExhausted, PIVOT_PROFILES, propose_experiment
from apps.runtime.missions import limits, run_mission
from core.interfaces.mission import Objective, check_interpretation, measurable_turn_walk
from core.memory.missions import MissionJournal
from core.memory.registry import Registry


TEXT = '向左转半圈，然后前进一步。'


def objective(text=TEXT, angle=180., steps=1):
    return Objective(instruction=text, kind='turn_then_walk', turn_degrees=angle, steps=steps)


class TurnMissionTests(unittest.TestCase):
    def test_signed_angle_order_and_footfalls_survive_translation(self):
        self.assertEqual(check_interpretation(objective(), TEXT), objective())
        right = objective('向右转九十度，然后向前走两步。', -90., 2)
        self.assertEqual(check_interpretation(right, right.instruction), right)
        for ob in [Objective(instruction=TEXT,kind='walk',steps=1), objective(angle=-180),
                   objective(angle=90), objective(steps=2), objective('先前进一步，然后向左转半圈。'),
                   objective('先向左转半圈，然后前进一步，再拿起杯子。'),
                   objective('向左转半圈，再向右转半圈，然后前进一步。')]:
            with self.assertRaises(ValueError):
                check_interpretation(ob, ob.instruction)
        self.assertIsNone(limits(objective(), 'standard'))
        for ob, surface in [(objective(angle=200),'standard'), (objective(),'low-friction')]:
            self.assertTrue(limits(ob, surface))
        old = Objective.model_validate(dict(instruction='向前走一步', kind='walk', steps=1))
        self.assertEqual(check_interpretation(old, old.instruction), old)

    def test_pending_legacy_instruction_can_enter_training_and_survives_restart(self):
        with TemporaryDirectory() as name:
            reg = Registry(Path(name)/'registry')
            old = Objective(instruction=TEXT, kind='unmodeled', unmet='turn missing')
            spec = dict(instruction=TEXT, objective=old.model_dump(), planner='local', surface='standard',
                        workers=1, max_rounds=0, seed=1, output_root=name)
            j = MissionJournal.create(reg, spec)
            with patch('apps.runtime.missions.measurable_turn_walk', return_value=None):
                state = run_mission(j)
            self.assertEqual(state['status'], 'capability_pending')
            before = (j.directory/'request.json').read_bytes()
            state = run_mission(j, resume=True, interpret_again=lambda _: objective())
            self.assertEqual(state['status'], 'budget_exhausted')
            self.assertEqual(state['recovered_objective']['kind'], 'turn_then_walk')
            self.assertEqual(state['attempts'][-1]['outcome'], 'missing')
            self.assertEqual(before, (j.directory/'request.json').read_bytes())
            with patch('apps.runtime.missions.train_candidate', side_effect=RuntimeError('test interruption')) as train:
                state = run_mission(j, resume=True, additional_rounds=1)
                self.assertEqual(train.call_args.args[0].turn_degrees,180.)
                self.assertEqual(state['blocked_stage'], 'training')
            self.assertEqual(json.loads(before)['objective']['kind'], 'unmodeled')

    def test_evolver_has_a_bounded_physical_experiment(self):
        defect = dict(reasons=['missing pivot and place'], surface='standard')
        plan = propose_experiment(objective(), defect, [], 'local', None)
        self.assertEqual(plan.curriculum, 'pivot_and_place')
        with self.assertRaises(CurriculumExhausted):
            propose_experiment(objective(), defect, [plan.curriculum]*len(PIVOT_PROFILES),'local',None)

    def test_new_capability_review_can_ground_the_whole_request_before_writing_a_proposal(self):
        ob = Objective(instruction='原地向右转九十度，再前进两步。', kind='unmodeled', unmet='missing turn')
        self.assertEqual(measurable_turn_walk(ob).turn_degrees, -90.)
        extra = ob.model_copy(update=dict(instruction=ob.instruction+'再拿杯子。'))
        self.assertIsNone(measurable_turn_walk(extra))
        with TemporaryDirectory() as name:
            reg = Registry(Path(name)/'registry')
            j = MissionJournal.create(reg, dict(instruction=ob.instruction, objective=ob.model_dump(),
                                      planner='local', surface='standard', workers=1, max_rounds=0, seed=1))
            state = run_mission(j)
            self.assertEqual([a['outcome'] for a in state['attempts']], ['unsupported', 'missing'])
            self.assertEqual(state['recovered_objective']['steps'], 2)
            self.assertEqual(state['status'], 'budget_exhausted')
