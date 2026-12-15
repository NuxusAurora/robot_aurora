"""Post-freeze test of a 30 s native stop in six new request conditions per surface."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from core.guardian.safety import SafetyTrip
from core.locomotion.phase_policy import PhaseActor
from core.locomotion.stopping import StopActor
from core.memory.registry import sha256
from scripts.evaluate_step_stop import Measurements, support_at_request
from simulation.motion_env import MotionEnv
from simulation.step_stop import approach_request, settle_from_step
from simulation.terrains.catalog import TerrainSpec

# Includes double support and each airborne foot, independently perturbed on each trial.
CASES = [(mu, 7400000 + i, t) for mu in (.4, .6)
         for i, t in enumerate((6.46, 9.54, 12.58, 18.58, 21.54, 24.46))]


def trial(job, gait_path, stop_path, gait_sha):
    mu, seed, when = job
    torch.set_num_threads(1)
    gait = PhaseActor.load(gait_path)
    actor = StopActor.load(stop_path, gait_sha)
    env = MotionEnv('long-native-stop', TerrainSpec(friction=mu))
    rng = np.random.default_rng(seed)
    env.reset(roll_rad=rng.uniform(-.003, .003), pitch_rad=rng.uniform(-.003, .003))
    metrics = Measurements()
    entry = capture = failure = None
    try:
        approach_request(env, gait, round(when / .002), metrics.observe)
        entry = support_at_request(env)
        settle_from_step(env, actor, metrics.observe)
        capture = env.steps
        metrics.capture_xy = env.data.qpos[:2].copy()
        for _ in range(15000):
            env.step()
            metrics.observe(env)
    except SafetyTrip as error:
        failure = str(error)
    passed = (failure is None and capture == round(when / .002) + 1000
              and metrics.hold_ticks == metrics.contact_ticks == 15000 and metrics.final_ticks == 14500
              and metrics.drift <= .015 and metrics.final_linear <= .03 and metrics.final_angular <= .10
              and metrics.final_joint <= .15 and metrics.final_tilt <= .10
              and env.control_status()['actuation_enabled'] and env.spinal.action == 'stop')
    return dict(friction=mu, seed=seed, request_s=when, capture_step=capture, entry=entry, failure=failure,
                passed=passed, final_control=env.control_status(), hold_ticks=metrics.hold_ticks,
                double_support_ticks=metrics.contact_ticks, max_hold_drift_m=metrics.drift,
                quiet_window_s=metrics.final_ticks * .002, max_quiet_linear_m_s=metrics.final_linear,
                max_quiet_angular_rad_s=metrics.final_angular, max_quiet_joint_rad_s=metrics.final_joint,
                max_quiet_tilt_rad=metrics.final_tilt)


def main():
    freeze = json.loads((HERE/'frozen.json').read_text())
    gait, stop = (Path(freeze[k]) for k in ('gait', 'stop_actor'))
    def verify():
        if any(sha256(ROOT/p) != freeze['sha256'][str(p)] for p in (gait, stop, Path('scripts/evaluate_step_stop.py'),
                                                                      Path('simulation/step_stop.py'))):
            raise RuntimeError('frozen model or measurement code changed')
    verify()
    run = partial(trial, gait_path=ROOT/gait, stop_path=ROOT/stop, gait_sha=sha256(ROOT/gait))
    with ProcessPoolExecutor(4) as pool, (HERE/'long-hold-trials.jsonl').open('x') as output:
        rows = []
        for row in pool.map(run, CASES):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            rows.append(row)
    verify()
    if not all(r['passed'] for r in rows):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
