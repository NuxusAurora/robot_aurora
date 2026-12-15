"""Fit a G1 leg policy to one optical recording of a human vertical jump."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from typing import NamedTuple
from zipfile import ZipFile

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'jump-takeoff-only-20261205'))
from evaluate import ACTION_TICKS, STAND_TICKS, TARGET_M, JumpActor, rollout
from core.locomotion.protocol import SCALE
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import PhaseJumpActor

SOURCE = HERE / 'JUMP_01.zip'
SOURCE_MD5 = '8731c0f855b34be723c88bb3aab362f9'
PARENT = HERE.parent / 'jump-knee-speed-20261205/search/height.npy'
PARENT_SHA = '1164f05ee3da162b54d144abd2835b087dbb189f6645aff9e6f4797d8ba58cc8'
TRAIN = 93027
DEVELOPMENT = (93041, 93047)
HOLDOUT = (93103, 93113, 93131, 93133, 93139, 93151, 93169, 93179)
GRID = PhaseJumpActor.CENTERS * 2
SAGITTAL_SCALE = SCALE[[0, 3, 4]]
LOW = np.array([.01, .32, .10, .12, .12, .12, -.14, -.14, -.14, -.35, 0.])
HIGH = np.array([.23, .86, .65, 1.02, 1.02, 1.02, .14, .14, .16, .60, .90])
SIGMA = np.array([.048, .16, .13, .16, .16, .16, .053, .053, .062, .22, .24])
GROUPS = ('human_height', 'human_thrust', 'hybrid_height', 'hybrid_thrust')


class Capture(NamedTuple):
    time: np.ndarray
    offsets_rad: np.ndarray
    pelvis_height_m: np.ndarray
    landmarks: dict


class Candidate(NamedTuple):
    name: str
    params: np.ndarray
    row: dict


def extract_capture(source=SOURCE):
    if hashlib.md5(source.read_bytes()).hexdigest() != SOURCE_MD5:
        raise ValueError('unexpected human motion capture file')
    with ZipFile(source) as archive, archive.open('JUMP_01/OPTIC.txt') as optical:
        frames = np.loadtxt(optical, delimiter=',')
    time = frames[:, 1]
    markers = frames[:, 2:].reshape(len(time), -1, 3)[:, :22].copy()
    needed = (2, 3, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20)
    for i in needed:
        for axis in range(3):
            coord = markers[:, i, axis]
            good = np.isfinite(coord)
            coord[:] = np.interp(time, time[good], coord[good])

    lateral = (markers[:20, 10] - markers[:20, 15]).mean(axis=0)[[0, 2]]
    lateral /= np.linalg.norm(lateral)
    forward = np.array([-lateral[1], lateral[0]])

    def segment_pitch(vector):
        return np.arctan2(vector[:, [0, 2]] @ forward, -vector[:, 1])

    def front_axis_pitch(vector):
        return np.arctan2(-vector[:, 1], vector[:, [0, 2]] @ forward)

    pelvis_pitch = front_axis_pitch(markers[:, 9] - markers[:, 18])
    legs = []
    for hip, knee, ankle, toe, heel in ((14, 10, 12, 3, 20), (17, 15, 19, 2, 13)):
        thigh = segment_pitch(markers[:, knee] - markers[:, hip])
        shank = segment_pitch(markers[:, ankle] - markers[:, knee])
        foot = front_axis_pitch(markers[:, toe] - markers[:, heel])
        legs.append(np.column_stack((-thigh - pelvis_pitch, thigh - shank, foot + shank)))
    offsets = np.mean(legs, axis=0)
    offsets -= offsets[:35].mean(axis=0)
    pelvis = markers[:, [9, 18], 1].mean(axis=1)
    crouch = int(np.argmin(np.where((time > 3.6) & (time < 4.35), pelvis, np.inf)))
    toes = markers[:, [2, 3], 1]
    clear = (toes > toes[:35].mean(axis=0) + .016).all(axis=1)
    onset = np.where(clear & (time > time[crouch]) & (time < 4.6))[0][0]
    touchdown = np.where(~clear & (time > time[onset] + .15))[0][0]
    apex = onset + int(np.argmax(pelvis[onset:touchdown]))
    landmarks = dict(start_s=3.35, crouch_s=float(time[crouch]), toe_off_proxy_s=float(time[onset]),
                     touchdown_proxy_s=float(time[touchdown]), finish_s=5.50,
                     peak_pelvis_rise_after_toe_off_m=float(pelvis[apex]-pelvis[onset]),
                     crouch_depth_m=float(pelvis[:35].mean()-pelvis[crouch]),
                     peak_push_off_rate_rad_s=np.max(np.abs(np.gradient(offsets, time, axis=0)[crouch:onset+1]),
                                                      axis=0).tolist())
    return Capture(time, offsets, pelvis, landmarks)


def fit(capture, parent, params):
    prep, dip, push = params[:3]
    amplitude, delays = params[3:6], params[6:9]
    toe_bias, blend = params[9:]
    crouch = prep + dip
    toe_off = crouch + push
    human_times = [capture.landmarks[k] for k in
                   ('start_s', 'crouch_s', 'toe_off_proxy_s', 'touchdown_proxy_s', 'finish_s')]
    weights = np.zeros(PhaseJumpActor.SHAPE)
    for joint in range(3):
        # Shift extension timing separately while retaining standing and crouch.
        launch = max(crouch + .055, toe_off + delays[joint])
        sim_times = [prep, crouch, launch, launch + .30, max(2., launch + .49)]
        samples = np.interp(GRID, sim_times, human_times)
        offset = np.interp(samples, capture.time, capture.offsets_rad[:, joint])
        offset *= np.clip((GRID - prep) / .12, 0., 1.) * amplitude[joint]
        if joint == 2:
            offset += toe_bias * np.exp(-.5 * ((GRID - launch + .045) / .085) ** 2)
        weights[joint, :len(GRID)] = offset / SAGITTAL_SCALE[joint]
    if blend:
        # Match the parent's takeoff to the demonstration before mixing their weights.
        phase = np.interp(GRID, [0., toe_off, 2.], [0., .97, 2.])
        aligned = parent.copy()
        aligned[:, :len(GRID)] = [np.interp(phase, GRID, row[:len(GRID)]) for row in parent]
        weights = (1 - blend) * weights + blend * aligned
    return weights


def replay(weights, seed):
    return rollout(JumpActor.from_weights(weights), seed)


def rank(row, group):
    if not row['confirmed']:
        return (0, min(row['max_ground_upward_m_s'], 1.), row['verified_steps'])
    if group.endswith('thrust'):
        return (1, row['takeoff_vz_m_s'], row['clearance_m'])
    return (1, row['clearance_m'], row['takeoff_vz_m_s'])


def search(output, generations, population, workers, checkpoint=None):
    if min(generations, population, workers) < 1 or population % len(GROUPS):
        raise ValueError('use positive counts and a population divisible by four')
    output.mkdir(parents=True, exist_ok=False)
    capture = extract_capture()
    write_json(output / 'capture.json', dict(source='https://zenodo.org/records/6600752',
        md5=SOURCE_MD5, marker_rate_hz=100, **capture.landmarks))
    parent = JumpActor.load(PARENT, PARENT_SHA).weights
    rng_seed = 2026120511 if checkpoint else 2026120509
    rng = np.random.default_rng(rng_seed)
    raw = np.array([.05, capture.landmarks['crouch_s'] - capture.landmarks['start_s'],
                    capture.landmarks['toe_off_proxy_s'] - capture.landmarks['crouch_s'],
                    1., 1., 1., 0., 0., 0., 0., 0.])
    teachers = {'native': raw, 'scaled': raw * (1, 1, 1, .45, .45, .45, 1, 1, 1, 1, 1)}
    slowed = teachers['scaled'].copy()
    slowed[2] *= 1.65
    teachers['slower_push'] = slowed
    archives = {group: [] for group in GROUPS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = partial(replay, seed=TRAIN)
        refs = {name: fit(capture, parent, params) for name, params in teachers.items()}
        refs['parent'] = parent
        data = list(pool.map(train, refs.values()))
        write_json(output / 'references.json', dict(zip(refs.keys(), data, strict=True)))
        if checkpoint:
            leaders = json.loads(checkpoint.read_bytes())['leaders']
            for i, (group, item) in enumerate(leaders.items()):
                params = np.array(item['params'], dtype=float)
                row = train(fit(capture, parent, params))
                archives[group].append(Candidate(f'previous-{i}', params, row))
        for gen in range(1, generations + 1):
            pending = []
            elite = {}
            for group in GROUPS:
                family = group.split('_')[0]
                candidates = archives[group] if not checkpoint else [
                    candidate for peer in GROUPS if peer.startswith(family) for candidate in archives[peer]]
                elite[group] = sorted(candidates, key=lambda c: rank(c.row, group), reverse=True)[:6]
            for i in range(population):
                group = GROUPS[i % len(GROUPS)]
                if not elite[group] or (gen <= 2 and not checkpoint) or i // len(GROUPS) % 6 == 5:
                    center = rng.uniform(LOW, HIGH)
                    if gen == 1 and i < len(GROUPS):
                        center = slowed.copy()
                        center[-1] = .60
                else:
                    choices = elite[group]
                    center = choices[0 if i // len(GROUPS) % 3 else int(rng.integers(len(choices)))].params.copy()
                    factor = (.11, .22, .40, .65, .88)[i // len(GROUPS) % 5] / (1 + .021 * gen)
                    center += factor * SIGMA * rng.standard_normal(len(LOW))
                params = np.clip(center, LOW, HIGH)
                params[-1] = np.clip(params[-1], .12, .90) if group.startswith('hybrid') else 0.
                pending.append((group, params))
            outcomes = list(pool.map(train, (fit(capture, parent, p) for _, p in pending)))
            for i, ((group, params), row) in enumerate(zip(pending, outcomes, strict=True)):
                archives[group].append(Candidate(f'g{gen:03d}-{i:02d}', params, row))
            leaders = {g: max(archives[g], key=lambda c: rank(c.row, g)) for g in GROUPS}
            write_json(output / f'generation-{gen:03d}.json', dict(trials=[
                dict(group=g, params=p.tolist(), metrics=row)
                for (g, p), row in zip(pending, outcomes, strict=True)
            ], leaders={g: dict(candidate=c.name, params=c.params.tolist(), metrics=c.row)
                        for g, c in leaders.items()}))
            status = ', '.join(f'{g} {c.row["clearance_m"]*1000:.2f}mm/{(c.row["takeoff_vz_m_s"] or 0.):.3f}m/s'
                               for g, c in leaders.items())
            print(f'{gen:02d}: {sum(row["confirmed"] for row in outcomes)}/{len(outcomes)} jumps | {status}', flush=True)
        shortlists = {g: sorted(archives[g], key=lambda c: rank(c.row, g), reverse=True)[:8] for g in GROUPS}
        shortlist = [item for group in GROUPS for item in shortlists[group]]
        weights = {item.name: fit(capture, parent, item.params) for item in shortlist}
        validation = {item.name: [item.row] for item in shortlist}
        for seed in DEVELOPMENT:
            runs = pool.map(partial(replay, seed=seed), weights.values())
            for name, row in zip(weights, runs, strict=True):
                validation[name].append(row)
    frozen = {}
    for group, choices in shortlists.items():
        winner = max(choices, key=lambda c: min(rank(row, group) for row in validation[c.name]))
        path = output / f'{group}.npy'
        np.save(path, weights[winner.name], allow_pickle=False)
        frozen[group] = dict(file=path.name, sha256=sha256(path), candidate=winner.name,
                             params=winner.params.tolist(), development=validation[winner.name])
    np.save(output / 'native.npy', refs['native'], allow_pickle=False)
    write_json(output / 'training.json', dict(training_seed=TRAIN, development_seeds=DEVELOPMENT,
        parent_sha256=PARENT_SHA, native_sha256=sha256(output / 'native.npy'),
        generations=generations, population=population, rng_seed=rng_seed,
        checkpoint_sha256=sha256(checkpoint) if checkpoint else None, controls=frozen))


def frozen_variants(directory):
    measurement = json.loads((directory / 'training.json').read_bytes())
    variants = dict(parent=(PARENT, PARENT_SHA), native=(directory / 'native.npy', measurement['native_sha256']))
    variants.update({key: (directory / item['file'], item['sha256'])
                     for key, item in measurement['controls'].items()})
    return variants


def verify(directory, output, workers):
    variants = frozen_variants(directory)
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, (path, digest) in variants.items():
            actor = JumpActor.load(path, digest)
            trials = list(pool.map(partial(replay, actor.weights), HOLDOUT))
            write_json(output / f'{name}.json', dict(weights_sha256=digest, confirmed_trials=sum(
                row['confirmed'] for row in trials), target_trials=sum(
                row['confirmed'] and row['clearance_m'] >= TARGET_M for row in trials), trials=trials))


def trace(directory, output):
    if output.exists():
        raise FileExistsError(output)
    records = {}
    for name, (path, digest) in frozen_variants(directory).items():
        actor = JumpActor.load(path, digest)
        series = []
        axes = neutral = requested = None

        def observe(env):
            nonlocal axes, neutral, requested
            sample = env.last_verified_sample
            tick = sample.step - STAND_TICKS
            if tick < 0:
                return
            if tick == 0:
                axes = [next(i for i, j in enumerate(env.robot.limits) if j.name == joint) for joint in
                        ('left_hip_pitch_joint', 'left_knee_joint', 'left_ankle_pitch_joint')]
                neutral = env.data.ctrl[axes].copy()
            else:
                mujoco.mj_subtreeVel(env.model, env.data)
                loads = sample.foot_normal_force_n
                series.append(dict(step=sample.step, elapsed_s=tick * float(env.model.opt.timestep),
                    com_z_m=float(env.data.subtree_com[env.robot.pelvis, 2]),
                    com_vz_m_s=float(env.data.subtree_linvel[env.robot.pelvis, 2]),
                    feet_load_n=loads.left + loads.right,
                    requested_rad=requested.tolist(), applied_rad=env.data.ctrl[axes].tolist(),
                    measured_rad=[sample.state.joint_position[i] for i in axes],
                    measured_rad_s=[sample.state.joint_velocity[i] for i in axes]))
            if tick < ACTION_TICKS and tick % 10 == 0:
                requested = neutral + actor.predict(tick / ACTION_TICKS, sample.state).offsets()[[0, 3, 4]]

        result = rollout(actor, HOLDOUT[0], observe)
        action = [sample for sample in series if sample['step'] <= (result['takeoff_step'] or result['verified_steps'])]
        requested_angles = np.array([sample['requested_rad'] for sample in action])
        applied_angles = np.array([sample['applied_rad'] for sample in action])
        positions = [sample['com_z_m'] for sample in action]
        errors = np.abs(requested_angles - applied_angles)
        records[name] = dict(weights_sha256=digest, takeoff=result, samples=series)
        if action:
            records[name].update(max_requested_applied_gap_rad=np.max(errors, axis=0).tolist(),
                fraction_target_gap_over_20_milliradians=float(np.mean(np.max(errors, axis=1) > .02)),
                com_drop_before_takeoff_or_trial_end_m=positions[0] - min(positions))
    write_json(output, dict(seed=HOLDOUT[0], joints=['hip_pitch', 'knee', 'ankle_pitch'], variants=records))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    train = sub.add_parser('search')
    train.add_argument('output', type=Path)
    train.add_argument('--generations', type=int, default=20)
    train.add_argument('--population', type=int, default=40)
    train.add_argument('--workers', type=int, default=8)
    train.add_argument('--checkpoint', type=Path)
    train.set_defaults(run=search)
    audit = sub.add_parser('verify')
    audit.add_argument('directory', type=Path)
    audit.add_argument('output', type=Path)
    audit.add_argument('--workers', type=int, default=8)
    audit.set_defaults(run=verify)
    diagnose = sub.add_parser('trace')
    diagnose.add_argument('directory', type=Path)
    diagnose.add_argument('output', type=Path)
    diagnose.set_defaults(run=trace)
    args = vars(cli.parse_args())
    args.pop('run')(**args)
