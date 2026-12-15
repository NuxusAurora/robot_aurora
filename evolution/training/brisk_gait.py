"""Fit one candidate to a single coherent four- and six-step demonstration curriculum."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from core.evaluator.walking import verdict
from core.locomotion.brisk_gait import BriskGaitActor, UNITS, valid_clock
from core.locomotion.level_gait import LEAD_FRAMES, SIDES, STAGES, STRIDE_M, TAIL_FRAMES, sequence
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.experiments.brisk_gait_teacher import BriskTeacher
from simulation.level_gait import run_level_gait


ROOT = Path(__file__).resolve().parents[2]
TRAINING_CASES = tuple((n, side) for n in (4, 6) for side in SIDES)


def capture(case, *, profile, output):
    torch.set_num_threads(1)
    steps, first = case
    teacher = BriskTeacher(steps, first, profile)
    row = run_level_gait(teacher, steps, first)
    reasons = verdict(row, steps, first, STRIDE_M)
    if reasons:
        raise ValueError(f'{steps}-step {first} demonstration failed: {reasons}')
    seed = 130400 + TRAINING_CASES.index(case)
    path = output / f'{steps}-{first}.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **teacher.samples(seed))
    return dict(steps=steps, first=first, seed=seed, frames=row['inference_count'], file=path.name,
                sha256=sha256(path), hold_ticks=row['double_support_ticks'])


def collect(output, profile, workers=4):
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        traces = list(pool.map(partial(capture, profile=profile, output=output), TRAINING_CASES))
    write_json(output/'samples.json', dict(profile=asdict(profile), traces=traces))


def read_samples(directory):
    manifest = json.loads((directory/'samples.json').read_bytes())
    clock = manifest['profile']['step_frames']
    if not valid_clock(clock) or [(t['steps'],t['first']) for t in manifest['traces']] != list(TRAINING_CASES):
        raise ValueError('invalid clock or incomplete training corpus')
    records = []
    for trace in manifest['traces']:
        steps, first = trace['steps'], trace['first']
        frames = steps * clock + LEAD_FRAMES + TAIL_FRAMES
        path = directory / trace['file']
        if (path.parent != directory or trace['file'] != f'{steps}-{first}.npz'
                or sha256(path) != trace['sha256'] or trace['frames'] != frames):
            raise ValueError('brisk demonstration checksum or duration mismatch')
        with np.load(path, allow_pickle=False) as archive:
            record = {k: archive[k] for k in archive.files}
        for key, shape in (('head', ()), ('progress', ()), ('state', (10,)), ('nominal', (10,)),
                           ('counter', (10,)), ('action', (12,)), ('counter_action', (12,)), ('nominal_action', (12,))):
            if record[key].shape != (frames, *shape) or not np.isfinite(record[key]).all():
                raise ValueError('invalid brisk training sample')
        heads, progress = [], []
        for phase in sequence(steps, first):
            count = clock + (LEAD_FRAMES if phase.stage == 'start' else TAIL_FRAMES if phase.stage == 'stop' else 0)
            heads.extend([phase.head] * count)
            progress.extend(np.arange(count)/(count-1))
        if not np.array_equal(record['head'], heads) or not np.array_equal(record['progress'], progress):
            raise ValueError('training samples do not match their physical phase')
        records.append(record)
    return clock, {k:np.concatenate([r[k] for r in records]) for k in records[0]}


def train(output, samples):
    clock, data = read_samples(samples)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    actor = BriskGaitActor(clock)
    units = np.asarray(UNITS)
    # Matched perturbations at the same phase isolate the sensor-to-action response.
    delta = (data['counter'] - data['nominal']) / units
    feedback = np.linalg.lstsq(delta, data['counter_action'] - data['nominal_action'], rcond=None)[0]
    errors = []
    with torch.no_grad():
        actor.feedback.weight.copy_(torch.from_numpy(feedback.T))
        for head in range(len(SIDES) * len(STAGES)):
            mask = data['head'] == head
            time = torch.from_numpy(data['progress'][mask])
            basis = actor.basis(time).numpy()
            residual = (data['action'][mask] + data['nominal_action'][mask]
                        - ((data['state'][mask]+data['nominal'][mask])/units) @ feedback) / 2
            weights = np.linalg.lstsq(basis, residual, rcond=1e-7)[0]
            actor.phase_weights[head].copy_(torch.from_numpy(weights))
            fitted = actor(head, time.float(), torch.from_numpy(data['state'][mask]).float()).numpy()
            errors.append(fitted.clip(-1, 1) - data['action'][mask])
    path = output/'actor.pt'
    actor.save(path)
    BriskGaitActor.load(path)
    sources = ('core/locomotion/brisk_gait.py', 'core/locomotion/level_gait.py', 'simulation/level_gait.py',
               'evolution/training/brisk_gait.py', 'evolution/experiments/brisk_gait_teacher.py',
               'artifacts/reports/nb12/demonstrations/probe.py', 'evolution/experiments/gait_reference.py',
               'evolution/experiments/single_step_teacher.py')
    result = dict(method='normalized radial-basis phase network and fitted ten-channel sensor projection',
                  model_sha256=sha256(path), samples_sha256=sha256(samples/'samples.json'),
                  steps=[4,6], observed_frames=len(data['head']), step_frames=clock,
                  observed_action_rmse=float(np.sqrt(np.mean(np.concatenate(errors)**2))),
                  sources={s:sha256(ROOT/s) for s in sources})
    write_json(output/'training.json', result)
    return result
