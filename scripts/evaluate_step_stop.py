"""Independent flat-ground qualification for the learned stepping-to-stop handoff."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.step_stop_metrics import (FINAL_WINDOW_TICKS, HANDOFF_TICKS, HOLD_TICKS, TICK_S,
                                              Measurements, support_at_request)
from core.guardian.safety import SafetyTrip
from core.locomotion.phase_policy import PhaseActor
from core.locomotion.stopping import StopActor
from core.memory.registry import sha256
from simulation.motion_env import MotionEnv
from simulation.step_stop import approach_request, settle_from_step
from simulation.terrains.catalog import TerrainSpec

POLICY = 'step-to-fixed-stop-flat-v1'
HISTORICAL = {s: (3.6, 5.5, 7.4, 8.2, 19., 24.2) for s in (4769000, 4769001)}
UNSEEN = {
    7300000: (.42, 4.846, 6.74, 12.76, 21.26, 29.998),
    7300001: (2.10, 5.14, 7.64, 10.06, 13.546, 26.62),
    7300002: (3.24, 6.24, 9.66, 12.22, 18.84, 27.36),
    7300003: (4.44, 7.06, 11.706, 16.12, 23.06, 28.78),
}
FRICTIONS = (.4, .6)


def suite():
    return [(split, seed, mu, round(t / TICK_S))
            for split, groups in [('historical', HISTORICAL), ('unseen', UNSEEN)]
            for mu in FRICTIONS for seed, times in groups.items() for t in times]


def trial(case, *, gait_path, stop_path, gait_sha256):
    split, seed, friction, request = case
    torch.set_num_threads(1)
    gait = PhaseActor.load(gait_path)
    actor = StopActor.load(stop_path, gait_sha256)
    env = MotionEnv('step-stop-evaluation', TerrainSpec(friction=friction))
    rng = np.random.default_rng(seed)
    env.reset(roll_rad=rng.uniform(-.003, .003), pitch_rad=rng.uniform(-.003, .003))
    if env.guardian.timestep != TICK_S:
        raise ValueError('unexpected evaluation timestep')
    metrics = Measurements()
    metrics.observe(env)
    entry = capture_step = failure = None
    try:
        approach_request(env, gait, request, metrics.observe)
        entry = support_at_request(env)
        settle_from_step(env, actor, metrics.observe)
        capture_step = env.steps
        metrics.capture_xy = env.data.qpos[:2].copy()
        for _ in range(HOLD_TICKS):
            env.step()
            metrics.observe(env)
    except SafetyTrip as error:
        failure = str(error)

    reasons = [failure] if failure else []
    if capture_step != request + HANDOFF_TICKS or env.steps != request + HANDOFF_TICKS + HOLD_TICKS:
        reasons.append('request-to-stop or hold timing failed')
    status = env.control_status()
    if status['action'] != 'stop' or not status['actuation_enabled'] or status['stop_reason'] is not None:
        reasons.append('fixed stop did not finish under actuation')
    reasons.extend(metrics.hold_failures())
    return dict(split=split, seed=seed, friction=friction, request_step=request, request_s=request * TICK_S,
                entry=entry, capture_step=capture_step, steps=env.steps, failure=failure, final_control=status,
                min_height_m=metrics.min_height, max_tilt_rad=metrics.max_tilt,
                max_joint_speed_rad_s=metrics.max_joint_speed, hold_ticks=metrics.hold_ticks,
                double_support_hold_ticks=metrics.contact_ticks, max_hold_drift_m=metrics.drift,
                final_window_ticks=metrics.final_ticks, max_final_linear_m_s=metrics.final_linear,
                max_final_angular_rad_s=metrics.final_angular, max_final_joint_rad_s=metrics.final_joint,
                max_final_tilt_rad=metrics.final_tilt, passed=not reasons, reasons=reasons)


def qualification(rows):
    identities = [(r['split'], r['seed'], r['friction'], r['request_step']) for r in rows]
    coverage = {}
    for friction in FRICTIONS:
        counts = {}
        for r in rows:
            if r['friction'] == friction and r['entry']:
                support = r['entry']['support']
                counts[support] = counts.get(support, 0) + 1
        coverage[str(friction)] = counts
    required = {'left_airborne', 'right_airborne', 'double'}
    qualified = (sorted(identities) == sorted(suite()) and all(r['passed'] for r in rows)
                 and all(required <= set(counts) for counts in coverage.values()))
    return qualified, coverage


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gait', type=Path)
    p.add_argument('stop_actor', type=Path)
    p.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    p.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/nb08')
    args = p.parse_args(argv)
    paths = (args.gait, args.stop_actor)
    before = [sha256(path) for path in paths]
    StopActor.load(args.stop_actor, before[0])
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid4().hex[:8]
    output = args.reports / ('stop-evaluation-' + run_id)
    output.mkdir(parents=True)
    run = partial(trial, gait_path=args.gait, stop_path=args.stop_actor, gait_sha256=before[0])
    rows = []
    traces = output / 'trials.jsonl'
    with ProcessPoolExecutor(max_workers=args.workers) as pool, traces.open('x') as out:
        for row in pool.map(run, suite()):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
    if [sha256(path) for path in paths] != before:
        raise RuntimeError('candidate weights changed during independent evaluation')
    qualified, coverage = qualification(rows)
    summary = dict(policy=POLICY, gait=str(args.gait), stop_actor=str(args.stop_actor),
                   gait_sha256=before[0], actor_sha256=before[1], evaluator_sha256=sha256(Path(__file__)),
                   runtime_sha256=sha256(ROOT/'simulation/step_stop.py'), trials_sha256=sha256(traces),
                   trials=len(rows), passed=sum(r['passed'] for r in rows), qualified=qualified,
                   guardian_stops=sum(r['final_control']['stop_reason'] is not None for r in rows),
                   request_support=coverage)
    with (output / 'summary.json').open('x') as out:
        json.dump(summary, out, indent=2)
        out.write('\n')
    print(output)
    print(json.dumps(summary))
    if not qualified:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
