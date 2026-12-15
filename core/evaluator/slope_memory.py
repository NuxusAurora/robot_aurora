"""Qualification and retention trials for a frozen, terrain-conditioned timed gait."""
from functools import partial
import hashlib
import json

from core.evaluator.slope_transfer import ROOT, angles, cases as first_cases, reasons
from core.locomotion.footsteps import SIDES
from core.locomotion.residual_footsteps import STRIDE, TIMED_SCHEMA, base_id, cycle_length, load_pair
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.walking import walk


FIRST_ARCHIVE = ROOT / 'artifacts/reports/slope-transfer-r1/paired/first'
POLICY = 'g1-slope-memory-ten-step-v1'


def accepted_first(blobs):
    raw = (FIRST_ARCHIVE / 'candidate.json').read_bytes()
    model = json.loads(raw)
    folder = FIRST_ARCHIVE / 'evaluation'
    decision = json.loads((folder / 'decision.json').read_bytes())
    trials = (folder / 'trials.json').read_bytes()
    suite = first_cases('first')
    rows = json.loads(trials)
    digest = hashlib.sha256(raw).hexdigest()
    if (decision['policy'] != 'nb11-residual-slope-transfer-v1' or decision['stage'] != 'first'
            or decision['passed'] is not True or decision['candidate_sha256'] != digest
            or hashlib.sha256(trials).hexdigest() != decision['trials_sha256']
            or model['base_id'] != base_id(blobs)
            or decision['decisions'] != [dict(case=c, reasons=[]) for c in suite]
            or len(rows) != len(suite) or any(reasons(r, c) for r, c in zip(rows, suite))):
        raise ValueError('first slope qualification or parent binding failed')
    load_pair(blobs, model)
    return model, digest


def trial(blobs, gait, case):
    if gait['schema'] != TIMED_SCHEMA:
        raise ValueError('invalid timed gait schema')
    timing = partial(cycle_length, gait['shortening'])
    timing(0.)
    terrain = dict(surface='slope', slope_deg=case['degrees']) if case['degrees'] else {}
    row = walk(load_pair(blobs, gait['residual']), case['steps'], case['first'], STRIDE,
               seed=case['seed'], angles=angles(case['seed']), cycle_decisions=timing, **terrain)
    if row['interrupted'] or row['failure_type'] == 'runtime':
        raise RuntimeError(row['failure'] or 'experimental trial interrupted')
    return row


def suite(replica, submission, *, generalization=False):
    start = 7841000 + 1000 * replica + 20 * submission
    grades = (1.75,) if generalization else (2., 0., 1.)
    if generalization:
        start += 500
    return [dict(degrees=deg, seed=start + 2 * i + j, first=side, steps=10)
            for i, deg in enumerate(grades) for j, side in enumerate(SIDES)]


def qualify(pool, blobs, file, directory, cases):
    raw = file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    gait = json.loads(raw)
    directory.mkdir(parents=True, exist_ok=False)
    rows = list(pool.map(partial(trial, blobs, gait), cases))
    items = [dict(case=c, reasons=reasons(r, c)) for c, r in zip(cases, rows, strict=True)]
    write_json(directory / 'trials.json', rows)
    if sha256(file) != digest:
        raise ValueError('qualified gait changed during trial')
    decision = dict(policy=POLICY, sha256=digest, trials_sha256=sha256(directory / 'trials.json'),
                    cases=items, passed=all(not item['reasons'] for item in items),
                    ticks=sum(r['completed_ticks'] for r in rows))
    write_json(directory / 'decision.json', decision)
    return decision
