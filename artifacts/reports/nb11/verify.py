"""Read back this stage's local mission journals, qualified weights, physics evidence and test log."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))

from core.evaluator.footstep_release import decide
from core.evaluator.walking import verdict
from core.interfaces.mission import Objective, check_interpretation
from core.memory.cognition_budget import CallBudget
from core.memory.footstep_registry import FootstepRegistry
from core.memory.missions import MissionJournal
from core.memory.registry import Registry, sha256


def mission(log, store):
    last = json.loads((HERE/log).read_text().splitlines()[-1])
    journal = MissionJournal(store.registry,last['mission'])
    assert Path(last['report']).parent == journal.directory
    with journal.locked() as (spec,state):
        assert state['status'] == last['status']
        objective = check_interpretation(Objective.model_validate(spec['objective']),spec['instruction'])
        attempts = []
        for attempt in state['attempts']:
            path = Path(attempt['evidence'])
            assert sha256(path) == attempt['sha256']
            result = json.loads(path.read_bytes())
            entry = dict(outcome=result['outcome'], reasons=result['reasons'], report=str(path.relative_to(ROOT)))
            if result.get('release'):
                release = result['release']
                with store.registry.connection() as db:
                    store.verified(db,release['evaluation'])
                row = result['measurements']
                assert row['surface'] == spec['surface']
                assert verdict(row,objective.steps,objective.leading,objective.stride) == result['reasons']
                assert (result['outcome']=='passed') == (not result['reasons'])
                entry.update(model=release['model'], lead_m=[f['lead_m'] for p in row['phases'] for f in p['flights']
                    if f['peak_m']>=.005 or abs(f['airborne_dx_m'])>=.015], sides=[p['side'] for p in row['phases']],
                    pelvis_dx_m=row['pelvis_dx_m'], double_support_ticks=row['double_support_ticks'],
                    completed_ticks=row['completed_ticks'], mechanical_work_j=row['work_j'])
            attempts.append(entry)
        rounds = []
        for experiment in state['rounds']:
            ev = experiment['evaluation']
            path = Path(ev['report'])
            assert sha256(path)==ev['sha256']
            report = json.loads(path.read_bytes())
            raw = path.with_name('trials.json')
            assert sha256(raw)==report['trials_sha256']
            failures = decide(json.loads(raw.read_bytes()),spec['surface'],report['stride_m'],experiment['model'])
            assert failures==report['failures'] and (not failures)==ev['passed']
            rounds.append(dict(curriculum=experiment['plan']['curriculum'], evaluation=ev['id'], model=experiment['model'],
                               passed_cases=report['trials']-len(failures), trials=report['trials'], accepted=ev['passed'],
                               report=str(path.relative_to(ROOT))))
        return dict(id=journal.id,instruction=objective.instruction,source=spec['source'],planner=spec['planner'],
                    surface=spec['surface'],status=state['status'],rounds=rounds,attempts=attempts,
                    journal=str(journal.directory.relative_to(ROOT)))


if __name__ == '__main__':
    registry = Registry(ROOT/'data/memory')
    store = FootstepRegistry(registry)
    names = ('live-brain','odd-steps','seven-cm','uneven-resumed','final-ten','unmodeled')
    missions = {name:mission(name+'.log',store) for name in names}
    missions['continuous-check'] = mission('continuous-check.log',FootstepRegistry(Registry(ROOT/'data/nb11-continuous-check')))
    assert missions['live-brain']['status']==missions['odd-steps']['status']==missions['seven-cm']['status']=='completed'
    assert [a['outcome'] for a in missions['seven-cm']['attempts']]==['failed','passed']
    assert missions['live-brain']['attempts'][-1]['model']==missions['odd-steps']['attempts'][0]['model']
    assert missions['uneven-resumed']['status']=='budget_exhausted' and store.lookup('uneven',.08) is None
    baseline = json.loads((HERE/'baseline.json').read_bytes())
    assert all(sha256(ROOT/file)==digest for file,digest in baseline.items())
    tests=(HERE/'final-tests.log').read_text()
    assert tests.rstrip().endswith('OK')
    print(json.dumps(dict(missions=missions,tests=int(re.search(r'Ran (\d+) tests',tests)[1]),
                     tests_sha256=sha256(HERE/'final-tests.log'),protected_files=len(baseline),
                     shared_cognition_usage=CallBudget(registry.root/'cognition.sqlite3').summary()),
                     indent=2,ensure_ascii=False))
