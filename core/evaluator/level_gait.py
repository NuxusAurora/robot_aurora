"""Fixed independent standard-flat qualification using real touchdown times and positions."""
import hashlib
from io import BytesIO
import math

import numpy as np
import torch

from core.evaluator.step_stop_metrics import TICK_S
from core.evaluator.walking import verdict
from core.locomotion.level_gait import LevelGaitActor
from simulation.level_gait import run_level_gait


POLICY = 'g1-level-gait-16cm-1.6s-v1'
STRIDE_M = .16
STEPS = 10
# Limits are in simulated seconds between actual landings and in metres per second.
INTERVAL_RANGE = (1.44, 1.76)
MEAN_INTERVAL_RANGE = (1.52, 1.68)
MIN_SPEED_M_S = .085


def cases():
    result = []
    for i in range(8):
        split = 'fixed' if i < 4 else 'heldout'
        seed = 1213000 + i if i < 4 else 1259000 + i
        limit = .003 if split == 'fixed' else .005
        angles = [0., 0.] if i == 0 else np.random.default_rng(seed).uniform(-limit, limit, 2).tolist()
        for first in ('left', 'right'):
            result.append(dict(split=split, seed=seed, angles=angles, first_foot=first))
    return result


def assess(row):
    reasons = verdict(row, row['requested_steps'], row['first_foot'], STRIDE_M)
    if row['surface'] != 'standard' or row['confirmed_steps'] != row['requested_steps']:
        reasons.append('continuous walking task incomplete')
    landings = []
    for phase in row['phases']:
        physical = [f for f in phase['flights'] if f['peak_m'] >= .005 or abs(f['airborne_dx_m']) >= .015]
        if len(physical) == 1:
            landings.append(physical[0])
    intervals = [(b['land_tick'] - a['land_tick']) * TICK_S for a, b in zip(landings, landings[1:])]
    metrics = dict(landing_leads_m=[f['lead_m'] for f in landings], landing_intervals_s=intervals,
                   pelvis_dx_m=row['pelvis_dx_m'], speed_between_landings_m_s=None, cadence_steps_min=None)
    if len(landings) != row['requested_steps'] or not intervals or any(t <= 0 for t in intervals):
        return metrics, [*reasons, 'incomplete cadence measurement']
    mean_interval = sum(intervals) / len(intervals)
    speed = (landings[-1]['landing_pelvis_x_m'] - landings[0]['landing_pelvis_x_m']) / sum(intervals)
    metrics.update(speed_between_landings_m_s=speed, cadence_steps_min=60 / mean_interval)
    if (any(not INTERVAL_RANGE[0] <= t <= INTERVAL_RANGE[1] for t in intervals)
            or not MEAN_INTERVAL_RANGE[0] <= mean_interval <= MEAN_INTERVAL_RANGE[1]):
        reasons.append('measured touchdown cadence outside target')
    if not math.isfinite(speed) or speed < MIN_SPEED_M_S:
        reasons.append('measured forward walking speed below target')
    return metrics, reasons


def trial(case, snapshot):
    torch.set_num_threads(1)
    actor = LevelGaitActor.load(BytesIO(snapshot))
    row = run_level_gait(actor, STEPS, case['first_foot'], angles=case['angles'])
    return dict(**row, split=case['split'], seed=case['seed'], model_sha256=hashlib.sha256(snapshot).hexdigest())


def decide(rows, digest):
    expected = cases()
    if len(rows) != len(expected):
        raise ValueError('incomplete level gait suite')
    observations = []
    for row, case in zip(rows, expected, strict=True):
        if (any(row[k] != v for k, v in case.items()) or row['requested_steps'] != STEPS
                or row['surface'] != 'standard' or row['model_sha256'] != digest):
            raise ValueError('level gait trial does not match frozen qualification')
        metrics, reasons = assess(row)
        observations.append(dict(**case, metrics=metrics, passed=not reasons, reasons=reasons))
    passed_count = sum(r['passed'] for r in observations)
    return dict(policy=POLICY, model_sha256=digest, trials=len(rows), passed_count=passed_count,
                passed=passed_count == len(rows), observations=observations)
