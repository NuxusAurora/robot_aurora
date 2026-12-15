"""Distill a neural braking candidate from ordinary stops in guarded MuJoCo rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.guardian.safety import SafetyTrip
from core.locomotion.phase_policy import PhaseActor
from core.locomotion.protocol import MotionCorrection, SCALE
from core.locomotion.stopping import BRAKE_DECISIONS, SCHEMA, StopActor
from core.memory.registry import sha256
from simulation.motion_env import MotionEnv
from simulation.step_stop import approach_request, settle_from_step
from simulation.terrains.catalog import TerrainSpec

TRAIN_TIMES = (.24, .80, 1.54, 2.28, 3.12, 4., 4.70, 5.28, 5.92, 6.56, 7.08, 7.82,
               8.52, 9.16, 9.80, 10.64, 11.32, 11.96, 12.54, 13.18, 13.88, 16.34, 21.48, 28.64)
VALIDATION_TIMES = (2.76, 6.16, 10.22, 12.90, 25.48, 29.36)


def teacher_labels(observations):
    """Offline minimum-endpoint-velocity interpolation and small pelvis feedback, in axis order."""
    x = np.asarray(observations)
    elapsed = x[:, 12:13]
    blend = elapsed**2 * (3 - 2 * elapsed)
    targets = (1 - blend) * x[:, :12]
    gate = (4 * blend * (1 - blend))[:, 0]
    for ankle in (4, 10):
        targets[:, ankle] += gate * (.20 * x[:, 14] + .015 * x[:, 16]) / SCALE[ankle]
        targets[:, ankle + 1] += gate * (.18 * x[:, 13] + .012 * x[:, 15]) / SCALE[ankle + 1]
    return np.clip(targets, -1, 1).astype(np.float32)


class Demonstrator:
    def __init__(self):
        self.observations = []
        self.actions = []

    def predict(self, obs):
        label = teacher_labels(np.array([obs.values]))[0]
        self.observations.append(obs.values)
        self.actions.append(label)
        return MotionCorrection.from_array(label)


def demonstration(job):
    path, split, seed, friction, when = job
    torch.set_num_threads(1)
    env = MotionEnv('stop-demonstration', TerrainSpec(friction=friction))
    rng = np.random.default_rng(seed)
    env.reset(roll_rad=rng.uniform(-.003, .003), pitch_rad=rng.uniform(-.003, .003))
    teacher = Demonstrator()
    reason = None
    request_contact = None
    try:
        approach_request(env, PhaseActor.load(path), round(when / env.guardian.timestep))
        request_contact = env.last_verified_sample.state.foot_contact.model_dump()
        settle_from_step(env, teacher)
        for _ in range(1000):
            env.step()
            state = env.last_verified_sample.state
            if not (state.foot_contact.left and state.foot_contact.right and state.base_height >= .69):
                raise ValueError('lost upright double support while holding stop')
    except (SafetyTrip, ValueError) as error:
        reason = str(error)
    row = dict(split=split, seed=seed, friction=friction, request_s=when, request_contact=request_contact,
               steps=env.steps, decisions=len(teacher.actions), failure=reason)
    return row, np.asarray(teacher.observations, dtype=np.float32), np.asarray(teacher.actions, dtype=np.float32)


def fit(train_x, train_y, valid_x, valid_y, seed, updates):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    features, labels = [train_x], [train_y]
    # Perturb only training states and relabel with the offline teacher. The saved validation
    # trajectories keep their measured states, targets and complete episode boundaries.
    for noise in (.25, .5, 1., 2.):
        x = train_x.copy()
        x[:, :12] = np.clip(x[:, :12] + rng.normal(0, .015 * noise, (len(x), 12)), -1, 1)
        x[:, 12] = rng.uniform(1 / BRAKE_DECISIONS, 1, len(x))
        x[:, 13:] += rng.normal(size=(len(x), 4)) * np.array([.005, .005, .02, .02]) * noise
        features.append(x)
        labels.append(teacher_labels(x))

    x = torch.from_numpy(np.concatenate(features))
    y = torch.from_numpy(np.concatenate(labels))
    vx, vy = torch.from_numpy(valid_x), torch.from_numpy(valid_y)
    actor = StopActor()
    actor.mean.copy_(x.mean(0))
    actor.scale.copy_(x.std(0).clamp_min(.025))
    opt = torch.optim.Adam(actor.parameters(), lr=.001)
    milestones = []
    for step in range(1, updates + 1):
        opt.param_groups[0]['lr'] = .00003 + .00097 * (1 + math.cos(math.pi * step / updates)) / 2
        batch = torch.randint(len(x), (256,))
        loss = (actor(x[batch]) - y[batch]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, updates // 2, updates):
            with torch.no_grad():
                diff = actor(vx) - vy
                milestones.append(dict(update=step, validation_mse=diff.square().mean().item(),
                                       validation_max_abs_error=diff.abs().max().item()))
    return actor.eval(), milestones, len(x)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gait', type=Path)
    parser.add_argument('output', type=Path, help='new isolated candidate directory')
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--updates', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=71301)
    args = parser.parse_args(argv)
    if args.updates < 1:
        parser.error('updates must be positive')
    gait_digest = sha256(args.gait)
    PhaseActor.load(args.gait)
    args.output.mkdir(exist_ok=False)
    jobs = [(args.gait, split, base + 100 * surface + i, mu, t)
            for split, base, times in [('train', 7110000, TRAIN_TIMES), ('validation', 7120000, VALIDATION_TIMES)]
            for surface, mu in enumerate((.4, .6)) for i, t in enumerate(times)]
    rows = []
    samples = {'train': [], 'validation': []}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / 'rollouts.jsonl').open('x') as log:
        for row, obs, actions in pool.map(demonstration, jobs):
            print(json.dumps(row), file=log, flush=True)
            rows.append(row)
            if row['failure'] is None:
                samples[row['split']].append((obs, actions))
    if any(row['failure'] is not None or row['decisions'] != BRAKE_DECISIONS for row in rows):
        raise RuntimeError('incomplete teacher rollouts, see rollouts.jsonl')
    if sha256(args.gait) != gait_digest:
        raise RuntimeError('stepping actor changed during collection')
    arrays = {}
    for split, episodes in samples.items():
        obs, actions = zip(*episodes, strict=True)
        arrays[split + '_x'] = np.concatenate(obs)
        arrays[split + '_y'] = np.concatenate(actions)
    data = args.output / 'demonstrations.npz'
    with data.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    actor, metrics, augmented_size = fit(
        arrays['train_x'], arrays['train_y'], arrays['validation_x'], arrays['validation_y'], args.seed, args.updates)
    path = args.output / 'actor.pt'
    actor.save(path, gait_digest)
    StopActor.load(path, gait_digest)
    manifest = dict(schema=SCHEMA, method='supervised distillation from guarded stopping demonstrations',
                    gait=str(args.gait), gait_sha256=gait_digest, actor_sha256=sha256(path),
                    sources={str(p.relative_to(ROOT)): sha256(p) for p in (
                        Path(__file__).resolve(), ROOT/'simulation/step_stop.py', ROOT/'core/locomotion/stopping.py')},
                    timesteps_per_trajectory=BRAKE_DECISIONS, measured_rows={k:len(v) for k,v in arrays.items() if k.endswith('_x')},
                    augmented_training_rows=augmented_size, updates=args.updates, seed=args.seed, learning_curve=metrics,
                    demonstrations_sha256=sha256(data), rollouts_sha256=sha256(args.output / 'rollouts.jsonl'))
    with (args.output / 'training.json').open('x') as out:
        json.dump(manifest, out, indent=2)
        out.write('\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
