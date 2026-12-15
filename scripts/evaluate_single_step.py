"""Independently test a frozen single-step candidate or watch one standard-flat episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.evaluator.single_step import POLICY, SingleStepMeasurements, cases, qualified
from core.guardian.safety import SafetyTrip
from core.locomotion.protocol import MotionCorrection
from core.locomotion.single_step import SingleStepActor
from core.memory.registry import sha256
from scripts.run_simulation import native_viewer
from simulation.motion_env import MotionEnv
from simulation.single_step import run_single_step


class ZeroOutput:
    def predict(self, obs):
        return MotionCorrection(unit=(0.,) * 12)


def frozen_actor(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('single-step candidate changed after freezing')
    return SingleStepActor.load(io.BytesIO(payload))


def trial(case, actor, *, viewer=False):
    split, seed, angle_bound = case
    env = MotionEnv(f'nb10-{split}-{seed}')
    angles = np.random.default_rng(seed).uniform(-angle_bound, angle_bound, 2)
    env.reset(roll_rad=angles[0], pitch_rad=angles[1])
    measure = SingleStepMeasurements(env)
    failure = None
    syncs = 0
    with native_viewer(env) if viewer else nullcontext() as window:
        observer = measure.observe
        if window is not None:
            with window.lock():
                window.cam.lookat[:] = (.04, 0., .62)
                window.cam.distance, window.cam.azimuth, window.cam.elevation = 2., 140., -9.
            start_time = time.monotonic()

            def observer(env):
                nonlocal syncs
                measure.observe(env)
                if env.steps % 8 == 0:
                    if not window.is_running():
                        raise SafetyTrip('viewer closed')
                    window.sync()
                    syncs += 1
                    time.sleep(max(0., start_time + env.data.time - time.monotonic()))
        try:
            run_single_step(env, actor, observer, measure.start, measure.capture)
        except (SafetyTrip, ValueError) as error:
            failure = str(error)
    return dict(split=split, seed=seed, angle_bound_rad=angle_bound,
                roll_rad=angles[0], pitch_rad=angles[1], friction=env.terrain.spec.friction,
                viewer_syncs=syncs, **measure.result(env, failure))


def paired_trial(case, *, actor_path, digest):
    torch.set_num_threads(1)
    return dict(candidate=trial(case, frozen_actor(actor_path, digest)), zero_output=trial(case, ZeroOutput()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actor', type=Path)
    p.add_argument('--reports', type=Path, default=ROOT/'artifacts/reports/nb10')
    p.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    p.add_argument('--viewer', action='store_true', help='show one unperturbed episode instead of qualifying')
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    digest = sha256(args.actor)
    actor = frozen_actor(args.actor, digest)
    prefix = 'viewer' if args.viewer else 'evaluation'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid4().hex[:8]
    output = args.reports / f'{prefix}-{run_id}'
    output.mkdir(parents=True)
    print(output, flush=True)
    if args.viewer:
        row = trial(('viewer', 0, 0.), actor, viewer=True)
        report = dict(mode='single episode', actor_sha256=digest, **row)
        success = row['passed']
    else:
        run_pair = partial(paired_trial, actor_path=args.actor, digest=digest)
        rows = []
        trace = output / 'trials.jsonl'
        with ProcessPoolExecutor(args.workers) as pool, trace.open('x') as stream:
            for pair in pool.map(run_pair, cases()):
                rows.append(pair)
                print(json.dumps(pair, allow_nan=False), file=stream, flush=True)
        candidate = [r['candidate'] for r in rows]
        baseline = [r['zero_output'] for r in rows]
        baseline_passes = sum(r['passed'] for r in baseline)
        success = qualified(candidate) and baseline_passes == 0
        report = dict(policy=POLICY, qualified=success, actor_sha256=digest, trials_sha256=sha256(trace),
                      groups={s:dict(passed=sum(r['passed'] for r in candidate if r['split'] == s),
                                     trials=sum(r['split'] == s for r in candidate)) for s in ('fixed','confirmation')},
                      zero_output_passed=baseline_passes, zero_output_trials=len(baseline),
                      guardian_stops=sum(r['final_control']['stop_reason'] is not None for r in candidate),
                      sources_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                                      (Path(__file__).resolve(), ROOT/'core/evaluator/single_step.py',
                                       ROOT/'core/evaluator/step_stop_metrics.py', ROOT/'simulation/single_step.py',
                                       ROOT/'core/locomotion/single_step.py')})
    if sha256(args.actor) != digest:
        raise ValueError('candidate changed during evaluation')
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)
    return 0 if success else 2


if __name__ == '__main__':
    sys.exit(main())
