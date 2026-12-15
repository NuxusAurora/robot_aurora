"""Independent fixed and reserved MuJoCo trials for a single immutable three-policy release."""
import json
from pathlib import Path

import numpy as np
import torch

from core.evaluator.footstep_release import evaluate_bundle, verify_bundle
from core.evaluator.turning import POLICY, verdict
from simulation.walking import walk


# First half covers canonical conditions, second half tests separately seeded initial attitudes.
CASES = ((141001, 180, 1, 'right'), (141002, -90, 2, 'left'),
         (141003, 15, 1, 'left'), (141004, -180, 1, 'right'),
         (142001, 180, 1, 'right'), (142002, -180, 1, 'left'),
         (142003, 90, 3, 'right'), (142004, -45, 2, 'left'))
REQUEST_SEED = 143001


def cases_for(degrees, count, first):
    if not 15 <= abs(degrees) <= 180 or type(count) is not int or not 1 <= count <= 20 or first not in ('left','right'):
        raise ValueError('requested case is outside the turn curriculum')
    request = (degrees, count, first)
    if any(case[1:] == request for case in CASES):
        return CASES
    return (*CASES, (REQUEST_SEED, *request))


def initial_angles(seed):
    bound = .003 if seed < 142000 else .005
    return np.random.default_rng(seed).uniform(-bound, bound, 2).tolist()


def trial(case, store, model, surface):
    torch.set_num_threads(1)
    seed, degrees, count, first = case
    actors, stride = store.load(model)
    return dict(model=model, stride_m=stride,
                **walk(actors, count, first, stride, turn_degrees=degrees, surface=surface,
                       angles=initial_angles(seed), seed=seed))


def decide(rows, surface, stride, model):
    json.dumps(rows, allow_nan=False)
    identities = tuple((r['seed'], r['requested_degrees'], r['requested_steps'], r['first_foot']) for r in rows)
    expected = CASES
    if len(identities) == len(CASES)+1:
        expected = cases_for(*identities[-1][1:])
    if surface != 'standard' or identities != expected:
        raise ValueError('incomplete or incompatible turn qualification conditions')
    failures = []
    for row in rows:
        if (row['angles'] != initial_angles(row['seed']) or row['surface'] != surface or row['model'] != model
                or row['interrupted'] or row['stride_m'] != stride):
            raise ValueError('turn trial does not match its registered candidate and conditions')
        if row.get('failure_type') == 'runtime':
            raise RuntimeError('infrastructure failure in turn qualification')
        reasons = verdict(row, row['requested_degrees'], row['requested_steps'], row['first_foot'], stride)
        if reasons:
            failures.append(dict(seed=row['seed'], reasons=reasons))
    return failures


def verify(ev, stride):
    n = json.loads(Path(ev['report']).read_bytes())['trials']
    if n not in (len(CASES), len(CASES)+1):
        raise ValueError('incomplete turn qualification evidence')
    verify_bundle(ev, stride, POLICY, n, decide)


def evaluate(store, model, surface, root, workers, *, objective=None):
    suite = cases_for(objective.turn_degrees, objective.steps, objective.leading) if objective else CASES

    def decide_requested(rows, trial_surface, stride, key):
        if [(r['seed'], r['requested_degrees'], r['requested_steps'], r['first_foot']) for r in rows] != list(suite):
            raise ValueError('qualification omitted the frozen mission objective')
        return decide(rows, trial_surface, stride, key)

    return evaluate_bundle(store, model, surface, root, workers, POLICY, suite, trial, decide_requested)
