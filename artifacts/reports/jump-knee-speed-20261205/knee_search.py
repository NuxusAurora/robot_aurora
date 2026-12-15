"""Retune knee extension timing for guarded G1 takeoff on flat ground."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

PREVIOUS = Path(__file__).resolve().parent.parent / 'jump-takeoff-only-20261205'
sys.path.insert(0, str(PREVIOUS))

from evaluate import ACTION_TICKS, STAND_TICKS, TARGET_M, JumpActor, rollout
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import PhaseJumpActor

PARENTS = {
    'height_parent': ('height', '827acc746c322a71eace523d55208b25ba24b6ecbdcba96d846774ec00a3b202'),
    'thrust_parent': ('thrust', '1c17975cfffd2c9d50d650cfdba1cc41fb6940a1971d5280cf969c8fab88d6bc'),
    'combined_parent': ('coupled', '5f94809f2a59e32bf8dde0b6743c9623e0050be894038b3b292dde4bfa679252'),
}
TRAIN_SEED = 875191
DEVELOPMENT_SEEDS = (85103, 85109)
HOLDOUT_SEEDS = (87211, 87221, 87223, 87231, 87251, 87253, 87257, 87277)
BRANCHES = ('height', 'faster_height', 'knee_speed')
KNEE = 1
PHASE = PhaseJumpActor.CENTERS
WINDOW_S = .120
AVERAGE_S = .020
MIN_FOOT_LOAD_N = 5.
MIN_SPEED_GAIN = .03


class Candidate(NamedTuple):
    name: str
    weights: np.ndarray
    metrics: dict


def knee_extension(trace, takeoff_step, dt):
    """Fastest sustained bilateral extension while both feet carry load."""
    if takeoff_step is None:
        return None
    steps = round(WINDOW_S / dt)
    average = round(AVERAGE_S / dt)
    window = [frame for frame in trace if takeoff_step - steps <= frame[0] < takeoff_step]
    speed = 0.
    for i in range(len(window) - average + 1):
        block = window[i:i + average]
        if block[-1][0] - block[0][0] != average - 1:
            continue
        if all(min(left_load, right_load) >= MIN_FOOT_LOAD_N for _, _, _, left_load, right_load in block):
            speed = max(speed, sum(min(-left, -right) for _, left, right, _, _ in block) / average)
    return speed


def measure(weights, seed):
    trace = []
    axes = None
    dt = None

    def observe(env):
        nonlocal axes, dt
        sample = env.last_verified_sample
        if axes is None:
            axes = tuple(next(i for i, joint in enumerate(env.robot.limits) if joint.name == name)
                         for name in ('left_knee_joint', 'right_knee_joint'))
            dt = float(env.model.opt.timestep)
        if sample.step <= STAND_TICKS:
            return
        left, right = (sample.state.joint_velocity[axis] for axis in axes)
        loads = sample.foot_normal_force_n
        trace.append((sample.step, left, right, loads.left, loads.right))

    row = rollout(JumpActor.from_weights(weights), seed, observe)
    row['loaded_knee_extension_rad_s'] = knee_extension(trace, row['takeoff_step'], dt)
    return row


def rank(row, branch, reference):
    if not row['confirmed']:
        return (0, row['max_ground_upward_m_s'], 0.)
    speed = row['loaded_knee_extension_rad_s']
    height = row['clearance_m']
    if branch == 'knee_speed':
        return (1, speed, height)
    if branch == 'faster_height':
        if speed >= reference + MIN_SPEED_GAIN:
            return (2, height, speed)
        return (1, speed, height)
    return (1, height, speed)


def retime(weights, launch, advance, extension, crouch):
    """Advance the knee basis locally and vary preload and extension weights."""
    tuned = weights.copy()
    knee = tuned[KNEE, :len(PHASE)]
    taper = np.exp(-.5 * ((PHASE - launch + .040) / .105) ** 2)
    knee[:] = np.interp(PHASE + advance * taper, PHASE, knee)
    knee += crouch * np.exp(-.5 * ((PHASE - launch + .130) / .048) ** 2)
    knee -= extension * np.exp(-.5 * ((PHASE - launch + .047) / .039) ** 2)
    return tuned


def launch_phase(candidate):
    step = candidate.metrics['takeoff_step']
    return (step - STAND_TICKS - 1) / ACTION_TICKS if step is not None else .48


def vary(candidate, rng, scale, branch):
    launch = launch_phase(candidate)
    weights = retime(candidate.weights, launch, rng.normal(.008, .026) * scale,
                     rng.normal(.06, .25) * scale, rng.normal(.07, .28) * scale)
    knots = launch + np.array([-.18, -.10, -.05, -.01, .045, .095])
    width = rng.uniform(.019, .055)
    basis = np.exp(-.5 * ((PHASE[None, :] - knots[:, None]) / width) ** 2)
    magnitude = np.array([.10, .18, .14]) if branch == 'knee_speed' else np.array([.15, .13, .19])
    weights[:, :len(PHASE)] += scale * magnitude[:, None] * (rng.standard_normal((3, len(knots))) @ basis)
    weights[:, len(PHASE):] += scale * .028 * rng.standard_normal((3, 4))
    return weights


def load_parents():
    return {key: JumpActor.load(PREVIOUS / 'verified-search' / f'{file}.npy', digest).weights
            for key, (file, digest) in PARENTS.items()}


def search(output, generations, population, workers, rng_seed):
    if min(generations, workers) < 1 or population < 12:
        raise ValueError('use positive generations and workers, and a population of at least 12')
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(rng_seed)
    parents = load_parents()
    train = partial(measure, seed=TRAIN_SEED)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        start_rows = list(pool.map(train, parents.values()))
        archive = [Candidate(name, weights, row) for (name, weights), row in
                   zip(parents.items(), start_rows, strict=True)]
        reference = start_rows[0]['loaded_knee_extension_rad_s']
        write_json(output / 'initial.json', dict(zip(parents, start_rows, strict=True)))
        for gen in range(1, generations + 1):
            elite = {branch: sorted(archive, key=lambda c: rank(c.metrics, branch, reference),
                                    reverse=True)[:6] for branch in BRANCHES}
            batch = []
            for i in range(population):
                if gen == 1:
                    candidate = archive[i % len(parents)]
                    tuned = retime(candidate.weights, launch_phase(candidate),
                                   (.018, .034, .051, .073)[i // 3 % 4],
                                   (.04, .18, .40)[i // 12 % 3], (.12, .23, .34)[i // 12 % 3])
                else:
                    branch = BRANCHES[i % len(BRANCHES)]
                    center = elite[branch][0 if i % 4 else int(rng.integers(6))]
                    scale = (.18, .35, .65, 1.0, 1.6)[i // 3 % 5] / (1 + .03 * gen)
                    tuned = vary(center, rng, scale, branch)
                batch.append(tuned)
            rows = list(pool.map(train, batch))
            archive.extend(Candidate(f'g{gen:03d}-{i:02d}', weights, row)
                           for i, (weights, row) in enumerate(zip(batch, rows, strict=True)))
            leaders = {branch: max(archive, key=lambda c: rank(c.metrics, branch, reference))
                       for branch in BRANCHES}
            write_json(output / f'generation-{gen:03d}.json', dict(
                trials=rows, leaders={key: dict(name=c.name, metrics=c.metrics) for key, c in leaders.items()}))
            high, fast, speed = (leaders[key].metrics for key in BRANCHES)
            print(f'{gen:02d}: {sum(row["confirmed"] for row in rows)}/{len(rows)} jumps; '
                  f'height {high["clearance_m"] * 1000:.2f} mm; '
                  f'faster knee + height {fast["clearance_m"] * 1000:.2f} mm '
                  f'at {fast["loaded_knee_extension_rad_s"]:.3f} rad/s; '
                  f'knee peak {speed["loaded_knee_extension_rad_s"]:.3f} rad/s', flush=True)
        short = {item.name: item for item in archive[:len(parents)]}
        for branch in BRANCHES:
            leaders = sorted(archive, key=lambda c: rank(c.metrics, branch, reference), reverse=True)[:10]
            short.update((item.name, item) for item in leaders)
        shortlist = {name: [item.metrics] for name, item in short.items()}
        for other_seed in DEVELOPMENT_SEEDS:
            rows = pool.map(partial(measure, seed=other_seed), (item.weights for item in short.values()))
            for name, row in zip(short, rows, strict=True):
                shortlist[name].append(row)
    references = [row['loaded_knee_extension_rad_s'] for row in shortlist['height_parent']]
    controls = {}
    for branch in BRANCHES:
        def worst_rank(name):
            return min(rank(row, branch, ref) for row, ref in zip(shortlist[name], references, strict=True))
        choice = max(shortlist, key=worst_rank)
        path = output / f'{branch}.npy'
        np.save(path, short[choice].weights, allow_pickle=False)
        controls[branch] = dict(candidate=choice, file=path.name, sha256=sha256(path))
    write_json(output / 'training.json', dict(
        training_seed=TRAIN_SEED, rng_seed=rng_seed, generations=generations, population=population,
        development_seeds=DEVELOPMENT_SEEDS, min_speed_gain_rad_s=MIN_SPEED_GAIN, controls=controls,
        parents=PARENTS, shortlist=shortlist))


def verify(search_dir, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    selection = json.loads((search_dir / 'training.json').read_bytes())['controls']
    weights = load_parents()
    for branch, item in selection.items():
        weights[branch] = JumpActor.load(search_dir / item['file'], item['sha256']).weights
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, actor in weights.items():
            rows = list(pool.map(partial(measure, actor), HOLDOUT_SEEDS))
            digest = PARENTS[key][1] if key in PARENTS else selection[key]['sha256']
            write_json(output / f'{key}.json', dict(weights_sha256=digest,
                confirmed_trials=sum(row['confirmed'] for row in rows),
                target_trials=sum(row['confirmed'] and row['clearance_m'] >= TARGET_M for row in rows),
                trials=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train_parser = commands.add_parser('search')
    train_parser.add_argument('output', type=Path)
    train_parser.add_argument('--generations', type=int, default=20)
    train_parser.add_argument('--population', type=int, default=36)
    train_parser.add_argument('--workers', type=int, default=8)
    train_parser.add_argument('--rng-seed', type=int, default=676105)
    train_parser.set_defaults(run=search)
    verify_parser = commands.add_parser('verify')
    verify_parser.add_argument('search_dir', type=Path)
    verify_parser.add_argument('output', type=Path)
    verify_parser.add_argument('--workers', type=int, default=8)
    verify_parser.set_defaults(run=verify)
    arguments = vars(parser.parse_args())
    arguments.pop('run')(**arguments)
