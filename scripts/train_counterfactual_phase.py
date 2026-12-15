"""Fit the v3 neural actor to offline examples with perturbed feedback observations."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.locomotion.phase_policy import PhaseActor, SCHEMA, harmonics
from core.locomotion.protocol import SCALE
from scripts.distill_phase_demonstrations import load_demonstration

# Quaternion, angular and linear velocities, gait clock, pelvis/foot positions.
INPUTS = [0, 1, 2, 3, 4, 5, 7, 8, *range(88, 96), 108, 109, 111, 114, *range(125, 135)]
JOINT_WEIGHTS = [1., 1.5, .2, 3., 2., 1.5] * 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def offline_labels(obs, frames, actions, pelvis):
    """Vectorized replay of the archived .85 sway/.5 angular gain training teacher."""
    position = pelvis[frames]
    velocity = (pelvis[frames + 1] - position) / .02
    left, right = obs[:, 111], obs[:, 114]  # feet relative to pelvis
    span = left - right
    lateral_error = -(left + right) / 2 - (.85 * position[:, 1] / .12) * span / 2
    lateral_velocity_error = obs[:, 8] - .85 * velocity[:, 1] * span / .24
    lateral = np.clip(-3 * lateral_error - .5 * lateral_velocity_error, -.22, .22)
    sagittal = np.clip(obs[:, 108] - position[:, 0] + .25 * (obs[:, 7] - velocity[:, 0]), -.12, .12)
    w, x, y, z = obs[:, 0], obs[:, 1] / 20, obs[:, 2] / 20, obs[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    roll_correction = np.clip(.5 * roll + .1 * obs[:, 4], -.12, .12)
    pitch_correction = np.clip(.5 * pitch + .1 * obs[:, 5], -.12, .12)
    phase = np.maximum(0, frames - 100) / 300
    swing = 1 - np.floor(phase).astype(int) % 2
    elapsed = phase % 1
    gate = np.clip((elapsed - .6) / .1, 0, 1) * np.clip((1 - elapsed) / .05, 0, 1)
    offsets = actions[frames] * SCALE
    for side, foot_y in enumerate((left, right)):
        base = 6 * side
        target_y = .118506455 * (1 if side == 0 else -1)
        placement = np.clip(.5 * (target_y - (obs[:, 109] + foot_y)) / .7, -.1, .1)
        placement *= gate * (swing == side)
        offsets[:, base] -= sagittal
        offsets[:, base + 1] += placement - lateral
        offsets[:, base + 4] += sagittal + pitch_correction
        offsets[:, base + 5] += lateral + roll_correction - placement
    return np.clip(offsets / SCALE, -1, 1).astype(np.float32)


def make_examples(files, actions, pelvis, rng):
    features, targets = [], []
    clock = np.asarray([harmonics(i * .02) for i in range(1500)], dtype=np.float32)
    for path in files:
        raw, recorded = load_demonstration(path)
        if len(raw) != len(clock):
            raise ValueError(f'expected one complete 30-second trajectory in {path}')
        times = np.arange(len(raw))
        replay = offline_labels(raw, times, actions, pelvis)
        if np.max(np.abs(replay - recorded)) > 2e-5:
            raise ValueError(f'offline teacher disagrees with recorded actions in {path}')
        for noise in (0., .35, 1., 2., 4.):
            x = raw.copy()
            if noise:
                axes = [1, 2, 4, 5, 7, 8, 108, 109, 111, 114]
                sd = np.array([.07, .07, .018, .018, .012, .012, .007, .007, .008, .008])
                x[:, axes] += rng.normal(size=(len(x), len(axes))) * sd * noise
                x[:, 0] = np.sqrt(np.maximum(0, 1 - (x[:, 1]/20)**2 - (x[:, 2]/20)**2 - x[:, 3]**2))
            labels = offline_labels(x, times, actions, pelvis) if noise else recorded
            features.append(np.column_stack((x, clock))[:, INPUTS])
            targets.append(labels)
    return torch.from_numpy(np.concatenate(features)), torch.from_numpy(np.concatenate(targets))


def normalized_net(actor, mean, scale):
    first, middle, last = actor.net[0], actor.net[2], actor.net[4]
    inactive = sorted(set(range(first.in_features)).difference(INPUTS))
    if torch.count_nonzero(first.weight[:, inactive]):
        raise ValueError('parent uses inputs outside the offline teacher observations')
    size = first.out_features
    net = nn.Sequential(nn.Linear(len(INPUTS), size), nn.Tanh(), nn.Linear(size, size),
                        nn.Tanh(), nn.Linear(size, last.out_features))
    with torch.no_grad():
        weights = first.weight[:, INPUTS]
        net[0].weight.copy_(weights * scale)
        net[0].bias.copy_(first.bias + weights @ mean)
    net[2].load_state_dict(middle.state_dict())
    net[4].load_state_dict(last.state_dict())
    return net


def raw_actor(net, mean, scale):
    actor = PhaseActor()
    with torch.no_grad():
        weights = net[0].weight / scale
        actor.net[0].weight.zero_()
        actor.net[0].weight[:, INPUTS] = weights
        actor.net[0].bias.copy_(net[0].bias - weights @ mean)
    actor.net[2].load_state_dict(net[2].state_dict())
    actor.net[4].load_state_dict(net[4].state_dict())
    return actor.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('demonstrations', type=Path, nargs='+')
    parser.add_argument('--holdout', nargs='+', type=int, required=True)
    parser.add_argument('--updates', type=int, nargs='+', default=[2000, 6500, 18000])
    parser.add_argument('--seed', type=int, default=37001)
    args = parser.parse_args()
    if sorted(set(args.updates)) != args.updates or args.updates[0] < 1:
        parser.error('checkpoint updates must be positive and increasing')
    files = sorted(f for d in args.demonstrations for f in d.glob('seed-*.npz'))
    seeds = [int(f.stem.removeprefix('seed-')) for f in files]
    if len(set(seeds)) != len(seeds) or not set(args.holdout) < set(seeds):
        parser.error('need distinct trajectories and disjoint nonempty training and holdout sets')
    train = [f for f, s in zip(files, seeds) if s not in args.holdout]
    valid = [f for f, s in zip(files, seeds) if s in args.holdout]
    with np.load(args.reference) as archive:
        actions, pelvis = archive['actions'], archive['pelvis']
    if (actions.shape != (1501, 12) or pelvis.shape != (1501, 3) or
            not np.isfinite(pelvis).all() or not np.isfinite(actions).all() or (abs(actions) > 1).any()):
        parser.error('expected a finite, bounded, 1501-frame reference')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    x, y = make_examples(train, actions, pelvis, np.random.default_rng(args.seed))
    vx, vy = make_examples(valid, actions, pelvis, np.random.default_rng(args.seed + 1))
    mean, scale = x.mean(0), x.std(0).clamp_min(.015)
    net = normalized_net(PhaseActor.load(args.parent), mean, scale)
    x, vx = (x - mean) / scale, (vx - mean) / scale
    optimizer = torch.optim.Adam(net.parameters(), lr=.00035)
    weights = torch.tensor(JOINT_WEIGHTS)
    args.output.mkdir(exist_ok=False)
    manifest = dict(schema=SCHEMA, method='supervised v3 distillation with counterfactual feedback',
                    parent=str(args.parent), parent_sha256=digest(args.parent), reference=str(args.reference),
                    reference_sha256=digest(args.reference), trainer_sha256=digest(Path(__file__)),
                    train_sha256={str(f):digest(f) for f in train}, heldout_sha256={str(f):digest(f) for f in valid},
                    training_rows=len(x), validation_rows=len(vx), seed=args.seed, updates=args.updates)
    (args.output / 'training.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for step in range(1, args.updates[-1] + 1):
        optimizer.param_groups[0]['lr'] = .000015 + .000335 * (1 + math.cos(math.pi * step / args.updates[-1])) / 2
        indices = torch.randint(len(x), (384,))
        loss = ((net(x[indices]) - y[indices]).square() * weights).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in args.updates:
            with torch.no_grad():
                validation = ((net(vx) - vy).square() * weights).mean().item()
            folder = args.output / f'update-{step}'
            folder.mkdir()
            path = folder / 'actor.pt'
            raw_actor(net, mean, scale).save(path)
            PhaseActor.load(path)
            metrics = dict(update=step, heldout_weighted_mse=validation, actor_sha256=digest(path))
            (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
            print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
