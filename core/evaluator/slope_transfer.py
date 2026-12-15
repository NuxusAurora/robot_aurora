"""Independent, frozen ten-step tests of acquired, retained and unseen slope skills."""
from functools import partial
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from core.evaluator.footstep_release import verify as verify_flat_release
from core.evaluator.walking import verdict
from core.locomotion.footsteps import SIDES
from core.locomotion.residual_footsteps import STRIDE, base_id, load_pair
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.walking import walk


ROOT = Path(__file__).resolve().parents[2]
FLAT = ROOT / 'evolution/candidates/nb11-development-d'
ACCEPTANCE = ROOT / 'artifacts/reports/nb11/standard-acceptance/decision.json'
FIRST, SECOND, UNSEEN = 1., 2., 1.5
POLICY = 'nb11-residual-slope-transfer-v1'


def verified_flat():
    blobs = {side: (FLAT / f'{side}.pt').read_bytes() for side in SIDES}
    decision = json.loads(ACCEPTANCE.read_bytes())
    verify_flat_release(dict(report=str(ACCEPTANCE), id=decision['evaluation'], model=base_id(blobs),
                             surface='standard', baseline=decision['baseline']), STRIDE)
    return blobs


def cases(stage):
    if stage not in ('first', 'final'):
        raise ValueError('unknown slope test suite')
    slopes = (0., FIRST) if stage == 'first' else (0., FIRST, SECOND, UNSEEN)
    start = 731500 if stage == 'first' else 836900
    return [dict(degrees=deg, seed=start + 2 * i + j, first=side, steps=10)
            for i, deg in enumerate(slopes) for j, side in enumerate(SIDES)]


def angles(seed):
    return np.random.default_rng(seed).uniform(-.002, .002, 2).tolist()


def simulate(blobs, candidate, case):
    degrees = case['degrees']
    ground = dict(surface='slope', slope_deg=degrees) if degrees else dict(surface='standard')
    row = walk(load_pair(blobs, candidate), case['steps'], case['first'], STRIDE,
               seed=case['seed'], angles=angles(case['seed']), **ground)
    if row['failure_type'] == 'runtime' or row['interrupted']:
        raise RuntimeError(row['failure'] or 'interrupted slope experiment')
    return row


def reasons(row, case):
    errors = verdict(row, case['steps'], case['first'], STRIDE)
    deg = case['degrees']
    if row['seed'] != case['seed'] or row['angles'] != angles(case['seed']):
        raise ValueError('slope trial initial state mismatch')
    if deg:
        rad = math.radians(deg)
        if (row['surface'] != 'slope' or row['slope_deg'] != deg
                or not np.allclose(row['terrain_normal'], [-math.sin(rad), 0., math.cos(rad)], atol=1e-8)):
            raise ValueError('physical slope mismatch')
    elif row['surface'] != 'standard':
        raise ValueError('retention trial did not use the standard flat environment')
    expected = STRIDE * math.tan(math.radians(deg))
    rises = row['ground_inputs_m']
    if len(rises) != case['steps'] or not np.allclose(rises, expected, atol=1e-8):
        errors.append('did not traverse the requested terrain on every footstep')
    return errors


def evaluate_frozen(pool, blobs, path, directory, stage):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    candidate = json.loads(raw)
    suite = cases(stage)
    directory.mkdir(parents=True, exist_ok=False)
    rows = list(pool.map(partial(simulate, blobs, candidate), suite))
    decisions = [dict(case=case, reasons=reasons(row, case)) for case, row in zip(suite, rows, strict=True)]
    write_json(directory / 'trials.json', rows)
    result = dict(policy=POLICY, stage=stage, candidate_sha256=digest,
                  trials_sha256=sha256(directory / 'trials.json'), decisions=decisions,
                  physics_ticks=sum(row['completed_ticks'] for row in rows),
                  passed=all(not result['reasons'] for result in decisions))
    if sha256(path) != digest:
        raise ValueError('frozen candidate changed during evaluation')
    write_json(directory / 'decision.json', result)
    return result
