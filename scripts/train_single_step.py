"""Collect standard-flat single-step demonstrations and fit an isolated PyTorch candidate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.locomotion.single_step import CLOCK_SIZE, DECISIONS, SingleStepActor
from core.memory.registry import sha256
from evolution.experiments.single_step_teacher import (
    Demonstrator, SingleStepReference, desired_offsets, reference_frames, teacher_labels,
)
from simulation.motion_env import MotionEnv
from simulation.single_step import run_single_step


TRAIN_SEEDS = tuple(range(8101000, 8101010))
VALID_SEEDS = (8102000, 8102001)


def demonstrate(seed, reference):
    rng = np.random.default_rng(seed)
    env = MotionEnv(f'single-step-demo-{seed}')
    angles = rng.uniform(-.003, .003, 2)
    env.reset(roll_rad=angles[0], pitch_rad=angles[1])
    teacher = Demonstrator(reference)
    run_single_step(env, teacher)
    return (np.asarray(teacher.observations, dtype=np.float32), np.asarray(teacher.actions),
            dict(seed=seed, initial_angles_rad=angles.tolist(), steps=env.steps,
                 decisions=len(teacher.actions), final_control=env.control_status()))


def fit(x, y, valid_x, valid_y, reference, seed, updates):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    frames = np.tile(np.arange(DECISIONS), len(x) // DECISIONS)
    # Fit the sensor projection on paired training observations at identical phase.
    # The phase network then learns the remainder, including gravity and swing timing.
    perturbed = x.copy()
    perturbed[:, CLOCK_SIZE:] += rng.normal(size=perturbed[:, CLOCK_SIZE:].shape) * .003
    desired = desired_offsets(x, frames, reference)
    if np.max(np.abs(np.clip(desired, -1, 1) - y)) > .00002:
        raise ValueError('teacher targets do not reproduce the measured training actions')
    counterfactual = desired_offsets(perturbed, frames, reference)
    actor = SingleStepActor()
    dx = (perturbed - x)[:, CLOCK_SIZE:] / actor.sensor_units.numpy()
    projection, _, rank, _ = np.linalg.lstsq(dx, counterfactual - desired, rcond=None)
    if rank != dx.shape[1]:
        raise ValueError('training set does not identify the sensor projection')
    with torch.no_grad():
        actor.sensors.weight.copy_(torch.from_numpy(projection.T))
    features, targets = torch.from_numpy(x), torch.from_numpy(desired)
    with torch.no_grad():
        target_phase = targets - actor.sensors(features[:, CLOCK_SIZE:] / actor.sensor_units)
    opt = torch.optim.Adam(actor.phase_net.parameters(), lr=.001)
    vx, vy = torch.from_numpy(valid_x), torch.from_numpy(valid_y)
    curve = []
    for step in range(1, updates + 1):
        opt.param_groups[0]['lr'] = .000025 + .000975 * (1 + math.cos(math.pi * step / updates)) / 2
        batch = torch.randint(len(x), (256,))
        error = actor.phase_net(features[batch, :CLOCK_SIZE]) - target_phase[batch]
        loss = error.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, updates // 2, updates):
            with torch.no_grad():
                delta = actor(vx).clamp(-1, 1) - vy
                curve.append(dict(update=step, validation_mse=delta.square().mean().item(),
                                  validation_max_abs=delta.abs().max().item()))
    # Fit local phase variation on training trajectories. All feedback features and
    # measured actions in validation remain held out of both optimization stages.
    clock = features[:DECISIONS, :CLOCK_SIZE]
    with torch.no_grad():
        residual = target_phase.reshape(-1, DECISIONS, y.shape[1]).mean(0) - actor.phase_net(clock)
        basis = actor.phase_basis(clock[:, :1].double())
        weights = torch.linalg.lstsq(basis, residual.double(), driver='gelsd').solution
        actor.local_phase.weight.copy_(weights.T.float())
        error = actor(vx).clamp(-1, 1) - vy
        curve.append(dict(update=updates, stage='fit radial phase units', validation_mse=error.square().mean().item(),
                          validation_max_abs=error.abs().max().item()))
    return actor.eval(), curve, len(dx)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='new candidate directory')
    p.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    p.add_argument('--updates', type=int, default=24000)
    p.add_argument('--seed', type=int, default=81001)
    args = p.parse_args(argv)
    if args.updates < 1:
        p.error('updates must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    teacher = SingleStepReference()
    ref = reference_frames(teacher)
    arrays, rows = {}, []
    with ProcessPoolExecutor(args.workers) as pool:
        for split, seeds in [('train', TRAIN_SEEDS), ('validation', VALID_SEEDS)]:
            demos = list(pool.map(partial(demonstrate, reference=ref), seeds))
            arrays[split + '_x'] = np.concatenate([x for x, _, _ in demos])
            arrays[split + '_y'] = np.concatenate([y for _, y, _ in demos])
            rows.extend(dict(split=split, **row) for _, _, row in demos)
    data = args.output / 'demonstrations.npz'
    with data.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    actor, curve, pairs = fit(arrays['train_x'], arrays['train_y'], arrays['validation_x'],
                              arrays['validation_y'], ref, args.seed, args.updates)
    path = args.output / 'actor.pt'
    actor.save(path)
    SingleStepActor.load(path)
    sources = [Path(__file__).resolve(), ROOT/'core/locomotion/single_step.py',
               ROOT/'evolution/experiments/single_step_teacher.py', ROOT/'evolution/experiments/gait_reference.py',
               ROOT/'simulation/single_step.py']
    manifest = dict(method='supervised distillation of standard-flat guarded single-step demonstrations',
                    schema=actor.metadata(), actor_sha256=sha256(path), data_sha256=sha256(data),
                    sources_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
                    reference=dict(lift_start_s=teacher.lift_start, lift_rise_s=teacher.lift_rise,
                                   preload_m=teacher.preload, sway_m=teacher.lateral_shift),
                    fit_seed=args.seed, updates=args.updates, training_rows=len(arrays['train_x']),
                    validation_rows=len(arrays['validation_x']), counterfactual_training_pairs=pairs,
                    episodes=rows, learning_curve=curve)
    (args.output / 'training.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(path, manifest['actor_sha256'], curve[-1], flush=True)


if __name__ == '__main__':
    main()
