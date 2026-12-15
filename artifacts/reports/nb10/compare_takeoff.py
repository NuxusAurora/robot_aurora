"""Probe training-only variations on one initial state before fitting a second actor."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core.evaluator.single_step import SingleStepMeasurements
from core.guardian.safety import SafetyTrip
from evolution.experiments.single_step_teacher import SingleStepReference, Demonstrator, reference_frames
from simulation.motion_env import MotionEnv
from simulation.single_step import run_single_step


def probe(params, seed=8101000):
    teacher = Demonstrator(reference_frames(SingleStepReference(*params)))
    angles = np.random.default_rng(seed).uniform(-.003, .003, 2)
    env = MotionEnv('single-step-takeoff-probe')
    env.reset(roll_rad=angles[0], pitch_rad=angles[1])
    m = SingleStepMeasurements(env)
    failure = None
    try:
        run_single_step(env, teacher, m.observe, m.start, m.capture)
    except SafetyTrip as exc:
        failure = str(exc)
    return dict(seed=seed, parameters=params, **m.result(env, failure))


if __name__ == '__main__':
    params = [(4.65, 1.10, 0., .12), (4.2, .85, .002, .12), (4.35, .72, .003, .115),
              (4.2, .85, .004, .11), (4.4, .75, .005, .12), (4.0, .65, .003, .112),
              (4.65, .72, .006, .118), (4.3, .62, .004, .118)]
    with ProcessPoolExecutor(6) as pool, Path(__file__).with_name('takeoff-probes.jsonl').open('x') as out:
        for row in pool.map(probe, params):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(row['parameters'], row['passed'], row['reasons'], len(row['flights']),
                  row['max_joint_speed_rad_s'], flush=True)
