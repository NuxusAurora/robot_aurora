"""Independent fixed and held-out trials of the same two weights at several sequence lengths."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from core.evaluator.walking import POLICY, verdict
from core.memory.registry import sha256
from simulation.walking import walk


def cases():
    counts = (1,1,2,2,4,4,3,3,5,5,10,10)
    return [(9101000+i if i<6 else 9102000+i, n, 'right' if i%2==0 else 'left') for i,n in enumerate(counts)]


def initial_angles(seed):
    bound = .003 if seed < 9102000 else .005
    return np.random.default_rng(seed).uniform(-bound, bound, 2).tolist()


def trial(case, store, model, surface):
    torch.set_num_threads(1)
    seed, count, first = case
    actors, stride = store.load(model)
    return dict(model=model, stride_m=stride, **walk(actors,count,first,stride,surface=surface,seed=seed,
                                                     angles=initial_angles(seed)))


def decide(rows, surface, stride, model):
    json.dumps(rows, allow_nan=False)
    if [(r['seed'],r['requested_steps'],r['first_foot']) for r in rows] != cases():
        raise ValueError('incomplete independent footstep suite')
    failures = []
    for row in rows:
        if (row['surface'] != surface or row['interrupted'] or row['model'] != model
                or row['stride_m'] != stride or row['angles'] != initial_angles(row['seed'])):
            raise ValueError('trial does not match qualification conditions')
        if row.get('failure_type') == 'runtime':
            raise RuntimeError('infrastructure failure in independent qualification')
        reasons = verdict(row,row['requested_steps'],row['first_foot'],stride)
        if surface == 'uneven' and row['requested_steps'] == 10 and not (
                row['max_ground_m'] > 0 and any(abs(h) > .0001 for h in row['ground_inputs_m'])):
            reasons.append('terrain trial did not encounter the raised surface')
        if reasons:
            failures.append(dict(seed=row['seed'],reasons=reasons))
    return failures


def verify(ev, stride):
    verify_bundle(ev, stride, POLICY, len(cases()), decide)


def verify_bundle(ev, stride, policy, case_count, decide_trials):
    path = Path(ev['report'])
    d = json.loads(path.read_bytes())
    trials = path.parent/'trials.json'
    if (d['policy'] != policy or d['evaluation'] != ev['id'] or d['model'] != ev['model']
            or d['surface'] != ev['surface'] or d['baseline'] != ev['baseline'] or d['stride_m'] != stride
            or d['passed'] is not True or d['failures'] or d['trials'] != case_count or d['trials_sha256'] != sha256(trials)
            or decide_trials(json.loads(trials.read_bytes()),ev['surface'],stride,ev['model'])):
        raise ValueError('footstep acceptance evidence is inconsistent')


def evaluate(store, model, surface, root, workers):
    return evaluate_bundle(store, model, surface, root, workers, POLICY, cases(), trial, decide)


def evaluate_bundle(store, model, surface, root, workers, policy, suite, run_trial, decide_trials):
    if not 1 <= workers <= 8:
        raise ValueError('workers must be in [1, 8]')
    _, stride = store.load(model)
    active = store.lookup(surface,stride,exact=True)
    baseline = active['release'] if active else None
    eid = uuid4().hex
    directory = root.resolve()/eid
    directory.mkdir(parents=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(partial(run_trial,store=store,model=model,surface=surface),suite))
    store.load(model)
    failures = decide_trials(rows,surface,stride,model)
    raw = directory/'trials.json'
    raw.write_text(json.dumps(rows,allow_nan=False)+'\n')
    decision = dict(evaluation=eid,policy=policy,model=model,surface=surface,stride_m=stride,baseline=baseline,
                    passed=not failures,failures=failures,trials_sha256=sha256(raw),trials=len(rows))
    path = directory/'decision.json'
    path.write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
    with store.registry.connection() as db:
        db.execute('INSERT INTO foot_evaluations VALUES(?,?,?,?,?,?,?)',
                   (eid,model,surface,baseline,int(not failures),str(path),sha256(path)))
        store.registry.event(db,'footsteps_evaluated',dict(model=model,evaluation=eid,passed=not failures))
    return decision, path
