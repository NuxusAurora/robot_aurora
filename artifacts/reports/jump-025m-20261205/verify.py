"""Independently replay the archived network under the original and predeclared fresh initial states."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.evaluator.jump import QUALIFICATION_SEEDS, verdict
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, trial

HERE = Path(__file__).resolve().parent


def replay(seed, *, path, digest, threshold):
    row = trial(JumpActor.load(path, digest), seed)
    reasons = verdict(row, threshold)
    return dict(passed=not reasons, reasons=reasons, measurements=row)


def verify():
    plan = json.loads((HERE/'acceptance-plan.json').read_bytes())
    directory = HERE/'workbench'
    state = json.loads((directory/'state.json').read_bytes())
    request = json.loads((directory/'request.json').read_bytes())
    candidate = state['rounds'][-1]
    threshold = plan['min_clearance_m']
    path = directory/'actor.npy'
    digest = sha256(path)
    decision = json.loads((directory/'decision.json').read_bytes())
    if (sha256(directory/'decision.json') != candidate['evaluation']['sha256'] or
            decision['model'] != digest or digest != candidate['model'] or
            threshold != decision['min_clearance_m'] or threshold != request['objective']['min_clearance_m'] or
            sha256(path) != json.loads((directory/'training.json').read_bytes())['sha256'] or
            list(QUALIFICATION_SEEDS) != plan['independent_seeds']):
        raise ValueError('snapshot does not match the frozen model, objective and independent decision')
    seeds = [*plan['independent_seeds'], plan['original_seed'], *plan['extra_frozen_seeds']]
    if len(set(seeds)) != len(seeds):
        raise ValueError('duplicate verification seed')
    with ProcessPoolExecutor(6) as pool:
        cases = list(pool.map(partial(replay,path=path,digest=digest,threshold=threshold),seeds))
    n = len(QUALIFICATION_SEEDS)
    if [case['measurements'] for case in cases[:n]] != decision['trials']:
        raise ValueError('independent trial measurements did not reproduce')
    result = dict(model=digest, min_clearance_m=threshold, plan_sha256=sha256(HERE/'acceptance-plan.json'),
                  qualification_reproduced=True, independent=cases[:n], original=cases[n], fresh=cases[n+1:])
    write_json(HERE/'verification.json', result)
    return result


if __name__ == '__main__':
    summary = verify()
    print(json.dumps(summary['original'], ensure_ascii=False))
