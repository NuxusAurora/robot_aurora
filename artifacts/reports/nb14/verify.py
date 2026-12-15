"""Verify the portable NB-14 qualification, frozen requests and physical replays."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from core.evaluator.turn_release import REQUEST_SEED, decide, verify
from core.evaluator.turning import verdict
from core.interfaces.mission import Objective, check_interpretation
from core.memory.footstep_registry import TurnWalkRegistry
from core.memory.registry import Registry, sha256


def read(path):
    return json.loads(path.read_bytes())


def main():
    decision = read(HERE/'qualification/decision.json')
    with TemporaryDirectory() as tmp:
        model = TurnWalkRegistry(Registry(Path(tmp))).register(HERE/'candidate')
    assert model == decision['model']
    verify(dict(report=HERE/'qualification/decision.json', id=decision['evaluation'], model=model,
                surface=decision['surface'], baseline=decision['baseline']), decision['stride_m'])
    rows = read(HERE/'qualification/trials.json')
    extra = read(HERE/'additional-trial.json')
    assert extra['seed'] == REQUEST_SEED and not decide([*rows, extra], 'standard', .08, model)
    for mode, outcomes in [('mission',['missing','passed']), ('resumed',['unsupported','missing','passed']),
                           ('reuse',['passed'])]:
        directory = HERE/mode
        spec, state = read(directory/'request.json'), read(directory/'state.json')
        events = read(directory/'events.json')
        assert events[0]['payload']['request_sha256'] == sha256(directory/'request.json')
        assert state['status'] == events[-1]['payload']['status'] == 'completed'
        assert [a['outcome'] for a in state['attempts']] == outcomes
        assert len(state['rounds']) == int(mode != 'reuse')
        if mode == 'resumed':
            assert spec['objective']['kind'] == 'unmodeled'
            assert read(directory/'decision.json')['trials_sha256'] == decision['trials_sha256']
            training = read(directory/'training.json')
            assert training['forward']['sha256'] == sha256(directory/'forward/training.json')
            assert training['sha256'] == read(HERE/'candidate/training.json')['sha256']
        obj = Objective.model_validate(state.get('recovered_objective') or spec['objective'])
        check_interpretation(obj, spec['instruction'])
        for attempt in state['attempts']:
            path = directory/Path(attempt['evidence']).name
            assert sha256(path) == attempt['sha256']
        replay = read(path)
        assert replay['release']['model'] == model and replay['outcome'] == 'passed'
        row = replay['measurements']
        assert not verdict(row, obj.turn_degrees, obj.steps, obj.leading, obj.stride)
        flight = next(f for f in row['phases'][0]['flights'] if f['clear_ticks'] >= 50)
        print(mode, state['status'], 'rounds', len(state['rounds']), 'signed degrees',
              round(row['turn']['handoff']['signed_degrees'], 3), 'landing lead cm',
              round(100*flight['lead_m'], 3), 'double support ticks', row['double_support_ticks'])
    print('Fixed and reserved qualification trials:', len(rows), 'additional frozen task:', extra['requested_degrees'])


if __name__ == '__main__':
    main()
