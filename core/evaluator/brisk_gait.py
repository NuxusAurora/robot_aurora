"""Paired independent physical assessment of faster walking and pelvis movement."""
import hashlib
import json
import math
from pathlib import Path

from core.evaluator.level_gait import assess as level_assess
from core.evaluator.pelvis import pelvis_motion
from core.evaluator.walking import verdict


POLICY_FILE = Path(__file__).resolve().parents[2] / 'artifacts/reports/nb13/policy.json'
POLICY_SHA256 = '6e1f7cc9b84701be29e7b55e9003bf453fecbef6cd1553b0261c78ed02c5b9bf'


def policy():
    contents = POLICY_FILE.read_bytes()
    if hashlib.sha256(contents).hexdigest() != POLICY_SHA256:
        raise ValueError('paired walking criteria changed')
    return json.loads(contents)


def measure(row, trace, baseline):
    walking, baseline_reasons = level_assess(row)
    reasons = baseline_reasons if baseline else verdict(row, row['requested_steps'], row['first_foot'], .16)
    if row['surface'] != 'standard' or row['confirmed_steps'] != row['requested_steps']:
        reasons.append('incomplete standard-flat walk')
    motion = {}
    if len(trace):
        motion = pelvis_motion(trace)
    if (not row['phases'] or not motion or motion['first_tick'] != row['phases'][0]['start_tick']+1
            or motion['last_tick'] != row['phases'][-1].get('end_tick')):
        reasons.append('missing active pelvis samples')
    return walking | motion, reasons


def assess_pair(rows, traces, case, candidate_digest):
    spec = policy()
    metrics, reasons = {}, []
    for name, digest in (('baseline', spec['baseline_sha256']), ('candidate', candidate_digest)):
        row = rows[name]
        if (any(row[k] != v for k, v in case.items()) or row['requested_steps'] != spec['steps']
                or row['model_sha256'] != digest):
            raise ValueError('paired trial does not match the frozen model and initial condition')
        metrics[name], issues = measure(row, traces[name], name == 'baseline')
        reasons.extend(f'{name}: {issue}' for issue in issues)
    old, new = metrics['baseline'], metrics['candidate']
    intervals = new['landing_intervals_s']
    if (len(intervals) != spec['steps']-1 or
            any(not spec['minimum_landing_interval_s'] <= t <= spec['maximum_landing_interval_s'] for t in intervals)):
        reasons.append('candidate touchdown intervals outside brisk range')
    for field, limit, lower in (
            ('speed_between_landings_m_s', spec['minimum_speed_ratio'], True),
            ('yaw_range_deg', spec['maximum_yaw_ratio'], False),
            ('lateral_range_m', spec['maximum_lateral_ratio'], False)):
        before, after = old.get(field), new.get(field)
        if before is None or after is None or not math.isfinite(after) or not (0 < before < math.inf):
            reasons.append(f'incomplete paired {field}')
        elif (after < limit * before if lower else after > limit * before):
            reasons.append(f'paired {field} outside limit')
    for axis in ('roll', 'pitch'):
        field = f'{axis}_range_deg'
        if field not in old or field not in new or new[field] > old[field] + spec[f'maximum_{axis}_increase_deg']:
            reasons.append(f'paired {axis} excursion outside limit')
    return dict(**case, metrics=metrics, passed=not reasons, reasons=reasons)
