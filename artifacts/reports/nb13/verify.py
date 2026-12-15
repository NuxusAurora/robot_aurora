"""Recompute the paired decisions from every recorded pelvis tick and all physical landings."""
import json
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from artifacts.reports.nb13.measure_hips import AXES
from core.evaluator.brisk_gait import POLICY_SHA256, assess_pair, policy
from core.memory.registry import sha256
from evolution.training.brisk_gait import read_samples
from scripts.evaluate_level_gait import snapshot


CANDIDATE = ROOT/'evolution/candidates/nb13-brisk-r1'
DIGEST = '3d4da8e35f9d34aa05eb3c31252dd6a6f1cc36e2d1b17ac9db6b0556c3a65809'
SUITES = dict(primary='primary-26f1a24fcfcd', confirmation='confirmation-44ad2fffadb0')


def read(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_suite(name, spec):
    directory = HERE/SUITES[name]
    stored = read(directory/'decision.json')
    raw = directory/'trials.json'
    require(stored['trials_sha256'] == sha256(raw) and stored['policy_sha256'] == POLICY_SHA256
            and stored['model_sha256'] == DIGEST and stored['baseline_sha256'] == spec['baseline_sha256']
            and stored['suite'] == name, 'suite identity mismatch')
    observations, records = [], read(raw)
    for case, record in zip(spec[name], records, strict=True):
        require(record['case'] == case and record['trace_file'] == f"{case['seed']}-{case['first_foot']}.npz",
                'missing, duplicated or mismatched trial')
        trace_file = directory/record['trace_file']
        require(sha256(trace_file) == record['trace_sha256'], 'pelvis trace checksum mismatch')
        with np.load(trace_file, allow_pickle=False) as traces:
            observation = assess_pair(record['rows'], traces, case, DIGEST)
            observations.append(observation)
            # Describe the six middle steps separately, after both feet have moved inward.
            record['cruise_lateral_m'] = {}
            for model, row in record['rows'].items():
                trace = traces[model]
                start, end = row['phases'][2]['start_tick'], row['phases'][7]['end_tick']
                middle = trace[(trace[:,0] > start) & (trace[:,0] <= end)]
                record['cruise_lateral_m'][model] = float(np.ptp(middle[:,5]))
    passed = sum(o['passed'] for o in observations)
    require(observations == stored['observations'] and len(observations) == stored['pairs']
            and passed == stored['passed_count'] == len(observations) and stored['passed'], 'suite decision mismatch')
    return records, observations


def stats(values):
    return dict(min=min(values), mean=mean(values), max=max(values))


def summarize(records, observations):
    result = dict(pairs=len(records))
    for model in ('baseline','candidate'):
        measurements = [o['metrics'][model] for o in observations]
        summary = {}
        for field in ('speed_between_landings_m_s','cadence_steps_min','yaw_range_deg','roll_range_deg','pitch_range_deg',
                      'lateral_range_m','landing_intervals_s','landing_leads_m','pelvis_dx_m'):
            values = [m[field] for m in measurements]
            summary[field] = stats(sum(values, []) if isinstance(values[0], list) else values)
        rows = [r['rows'][model] for r in records]
        result[model] = summary | dict(cruise_lateral_m=stats([r['cruise_lateral_m'][model] for r in records]),
                guardian_stops=sum(r['control']['stop_reason'] is not None for r in rows),
                minimum_double_support_ticks=min(r['double_support_ticks'] for r in rows),
                verified_landings=sum(r['confirmed_steps'] for r in rows))
    return result


def verify_hip_joints(spec):
    results = read(HERE/'hip-joints/results.json')
    cases = [(name, first) for name in ('baseline','candidate') for first in ('left','right')]
    for (name, first), result in zip(cases, results, strict=True):
        path = HERE/'hip-joints'/f'{name}-{first}.npz'
        digest = DIGEST if name == 'candidate' else spec['baseline_sha256']
        require(result['model'] == name and result['first'] == first and result['model_sha256'] == digest
                and result['trace'] == path.name and result['trace_sha256'] == sha256(path), 'wrong hip joint trace')
        with np.load(path, allow_pickle=False) as data:
            ticks = 8550 if name == 'candidate' else 9550
            require(np.array_equal(data['tick'], np.arange(501,501+ticks)) and tuple(data['joint_names']) == AXES
                    and data['angles_rad'].shape == (ticks,len(AXES)), 'incomplete hip joint trace')
            values = dict(zip(AXES, np.rad2deg(np.ptp(data['angles_rad'], axis=0)), strict=True))
            require(result['full_range_deg'] == values, 'hip angle excursion mismatch')


def main():
    spec = policy()
    require(sha256(ROOT/'core/evaluator/walking.py') == spec['physical_criteria_sha256'] and
            sha256(ROOT/'core/evaluator/pelvis.py') == spec['pelvis_measurement_sha256'], 'measurement code changed')
    _, digest = snapshot(CANDIDATE)
    require(digest == DIGEST, 'qualified neural weights changed')
    samples = HERE/'samples-r1'
    clock, data = read_samples(samples)
    training = read(CANDIDATE/'training.json')
    require(sha256(samples/'samples.json') == training['samples_sha256'] and clock == training['step_frames']
            and len(data['head']) == training['observed_frames'] and training['steps'] == [4,6]
            and read(samples/'samples.json')['profile'] == read(HERE/'profile-r1.json')
            and all(sha256(ROOT/s) == v for s,v in training['sources'].items()), 'training evidence changed')
    previous = HERE.parent/'nb12'
    protected = read(previous/'baseline.json')
    require(all(sha256(ROOT/f) == v for f,v in protected.items())
            and read(HERE/'nb12-audit.json') == read(previous/'summary.json'), 'historical evidence changed')
    records, observations = [], []
    for name in SUITES:
        rows, decisions = verify_suite(name, spec)
        records.extend(rows)
        observations.extend(decisions)
    verify_hip_joints(spec)
    demo = HERE/'demo-r1'
    movie = read(demo/'run.json')
    require(sha256(demo/'comparison.mp4') == movie['movie_sha256'] and sha256(demo/'pelvis.npz') == movie['traces_sha256']
            and movie['fps'] == 25 and movie['physics_ticks_per_frame'] == 20 and
            movie['panel_frames'] == {name:row['completed_ticks']//20 for name,row in movie['rows'].items()}
            and movie['frames'] == max(movie['panel_frames'].values()), 'recording identity or timing mismatch')
    with np.load(demo/'pelvis.npz', allow_pickle=False) as traces:
        case = next(c for c in spec['primary'] if c['angles'] == [0.,0.] and c['first_foot'] == 'right')
        observed = assess_pair(movie['rows'], traces, case, DIGEST)
        require(observed == movie['observation'] and observed['passed'], 'unqualified comparison replay')
    tests = re.search(r'Ran (\d+) tests[^\n]*\n\s*OK\s*$', (HERE/'tests.log').read_text())
    require(tests, 'incomplete regression run')
    print(json.dumps(dict(model_sha256=DIGEST, policy_sha256=POLICY_SHA256, primary=len(spec['primary']),
                          confirmation=len(spec['confirmation']), all_pairs=summarize(records,observations),
                          full_tests=int(tests[1]), tests_sha256=sha256(HERE/'tests.log'),
                          movie_sha256=movie['movie_sha256']), indent=2))


if __name__ == '__main__':
    main()
