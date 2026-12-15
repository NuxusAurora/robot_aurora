"""Measure the six relative hip joint angles in matched, level ten-step replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.evaluator.walking import verdict
from core.locomotion.brisk_gait import BriskGaitActor
from core.locomotion.level_gait import LevelGaitActor
from core.memory.missions import write_json
from core.memory.registry import sha256
from scripts.evaluate_brisk_gait import BASELINE
from scripts.evaluate_level_gait import snapshot
from simulation.level_gait import run_level_gait


AXES = tuple(f'{side}_hip_{axis}_joint' for side in ('left','right') for axis in ('roll','yaw','pitch'))


def measure(case, *, candidate, output):
    name, first = case
    torch.set_num_threads(1)
    weights, digest = snapshot(BASELINE if name == 'baseline' else candidate)
    actor = (LevelGaitActor if name == 'baseline' else BriskGaitActor).load(BytesIO(weights))
    ticks = []
    addresses = None

    def observe(env):
        nonlocal addresses
        if env.spinal.action == 'walk_forward':
            if addresses is None:
                addresses = [int(env.model.jnt_qposadr[env.model.joint(k).id]) for k in AXES]
            ticks.append((env.steps, *env.data.qpos[addresses]))

    row = run_level_gait(actor, 10, first, on_tick=observe)
    reasons = verdict(row, 10, first, .16)
    if reasons:
        raise ValueError(reasons)
    trace = np.asarray(ticks)
    path = output / f'{name}-{first}.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, tick=trace[:,0].astype(int), joint_names=np.asarray(AXES), angles_rad=trace[:,1:])
    return dict(model=name, first=first, model_sha256=digest, trace=path.name, trace_sha256=sha256(path),
                full_range_deg=dict(zip(AXES,np.rad2deg(np.ptp(trace[:,1:], axis=0)),strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [(model, side) for model in ('baseline','candidate') for side in ('left','right')]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(partial(measure, candidate=args.candidate, output=args.output), cases))
    write_json(args.output/'results.json', results)


if __name__ == '__main__':
    main()
