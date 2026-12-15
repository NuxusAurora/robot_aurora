"""Independent joint acceptance of a stepping actor and its paired braking actor."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing
from pathlib import Path
from uuid import uuid4

from core.evaluator.step_stop_metrics import FINAL_WINDOW_TICKS, HANDOFF_TICKS, HOLD_TICKS, MAX_RELEASE_JOINT_SPEED_RAD_S
from core.memory.registry import sha256
from scripts import evaluate_motion as gait_eval, evaluate_step_stop as stop_eval

POLICY = 'g1-flat-step-and-stop-release-v1'
GAIT_SUITES = {'standard': (500000, 20, None),
               'low-friction': (gait_eval.LOW_FRICTION_FIRST_SEED, 16, gait_eval.LOW_FRICTION_TERRAIN)}


def _gait_pass(row):
    sequence = row['alternation']
    return (row['passed'] is True and row['failure'] is None and not row['reasons'] and row['steps'] == 15000
            and len(sequence) >= 4 and all(s in (0, 1) for s in sequence)
            and all(a != b for a, b in zip(sequence, sequence[1:]))
            and row['lift_events'] == [sequence.count(0), sequence.count(1)] and min(row['lift_events']) >= 2
            and 0 <= row['displacement_m'] <= .15 and 0 <= row['mechanical_work_j'] <= 500
            and 0 <= row['peak_tilt_rad'] <= .30)


def _stop_pass(row):
    status = row['final_control']
    return (row['passed'] is True and row['failure'] is None and not row['reasons']
            and row['capture_step'] == row['request_step'] + HANDOFF_TICKS
            and row['steps'] == row['capture_step'] + HOLD_TICKS
            and row['hold_ticks'] == row['double_support_hold_ticks'] == HOLD_TICKS
            and row['final_window_ticks'] == FINAL_WINDOW_TICKS
            and status['action'] == 'stop' and status['actuation_enabled'] is True and status['stop_reason'] is None
            and row['min_height_m'] >= .69 and 0 <= row['max_tilt_rad'] <= .30
            and 0 <= row['max_joint_speed_rad_s'] <= MAX_RELEASE_JOINT_SPEED_RAD_S
            and 0 <= row['max_hold_drift_m'] <= .015
            and 0 <= row['max_final_linear_m_s'] <= .03 and 0 <= row['max_final_angular_rad_s'] <= .10
            and 0 <= row['max_final_joint_rad_s'] <= .15 and 0 <= row['max_final_tilt_rad'] <= .10)


def decide(raw):
    groups = {}
    accepted = True
    for surface, (first, count, _) in GAIT_SUITES.items():
        rows = raw['gait'][surface]
        valid_seeds = sorted(r['seed'] for r in rows) == list(range(first, first + count))
        passed = sum(_gait_pass(r) for r in rows)
        groups[surface] = dict(trials=len(rows), passed=passed)
        accepted = accepted and valid_seeds and passed == count
    stops = raw['stop']
    complete, support = stop_eval.qualification(stops)
    passes = sum(_stop_pass(r) for r in stops)
    groups['stop'] = dict(trials=len(stops), passed=passes, support=support)
    return accepted and complete and passes == len(stops), groups


def verify_decision(evaluation, pair):
    path = Path(evaluation['report_path'])
    report_bytes = path.read_bytes()
    if hashlib.sha256(report_bytes).hexdigest() != evaluation['report_sha']:
        raise ValueError('motion evaluation decision was modified')
    report = json.loads(report_bytes)
    raw = (path.parent / 'trials.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != report['trials_sha256']:
        raise ValueError('motion evaluation trials were modified')
    passed, groups = decide(json.loads(raw))
    if (not passed or report['passed'] is not True or report['groups'] != groups
            or report['policy'] != POLICY or report['evaluation_id'] != evaluation['id']
            or report['baseline_release'] != evaluation['baseline_release'] or report['pair_id'] != pair.id
            or (report['gait_sha256'], report['stop_sha256']) != (pair.gait_sha, pair.stop_sha)):
        raise ValueError('motion decision does not qualify this pair')


def evaluate_pair(motion, pair_id, reports: Path, workers=4):
    if not 1 <= workers <= 8:
        raise ValueError('workers must be in [1, 8]')
    pair = motion.pair(pair_id)
    pair.load()
    baseline = motion.release_id()
    evaluation_id = uuid4().hex
    run = reports.resolve() / evaluation_id
    run.mkdir(parents=True, exist_ok=False)
    raw = {'gait': {}}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for surface, (first, count, terrain) in GAIT_SUITES.items():
            tasks = [(pair.gait, seed, 'feedback-v3') for seed in range(first, first + count)]
            raw['gait'][surface] = list(pool.map(partial(gait_eval.trial, terrain=terrain), tasks))
        run_stop = partial(stop_eval.trial, gait_path=pair.gait, stop_path=pair.stop, gait_sha256=pair.gait_sha)
        raw['stop'] = list(pool.map(run_stop, stop_eval.suite()))
    pair.load()
    passed, groups = decide(raw)
    traces = run / 'trials.json'
    traces.write_text(json.dumps(raw, indent=2, allow_nan=False) + '\n')
    decision = dict(policy=POLICY, evaluation_id=evaluation_id, pair_id=pair.id, baseline_release=baseline,
                    gait_sha256=pair.gait_sha, stop_sha256=pair.stop_sha, trials_sha256=sha256(traces),
                    passed=passed, groups=groups)
    path = run / 'decision.json'
    path.write_text(json.dumps(decision, indent=2, allow_nan=False) + '\n')
    with motion.registry.connection() as db:
        db.execute('INSERT INTO motion_evaluations VALUES(?,?,?,?,?,?)',
                   (evaluation_id, pair.id, baseline, int(passed), str(path), sha256(path)))
        motion.registry.event(db, 'motion_evaluated', {'evaluation_id': evaluation_id, 'pair_id': pair.id,
                                                       'passed': passed, 'report': str(path)})
    return decision
