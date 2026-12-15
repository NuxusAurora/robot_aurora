"""Fit a neural candidate to archived physical demonstrations and local sensor perturbations."""
import json
from pathlib import Path

import numpy as np
import torch

from core.locomotion.level_gait import LevelGaitActor, SIDES, STAGES
from core.memory.missions import write_json
from core.memory.registry import sha256


def read_samples(directory):
    manifest = json.loads((directory/'samples.json').read_text())
    traces = manifest['traces']
    expected = {(name, n, side) for name in ('line-8', 'line-14') for n in (4, 6) for side in SIDES}
    if len(traces) != len(expected) or {(t['profile'], t['steps'], t['first']) for t in traces} != expected:
        raise ValueError('incomplete demonstration set')
    records = []
    for t in traces:
        path = directory / t['file']
        if path.parent != directory or sha256(path) != t['sha256']:
            raise ValueError('training sample checksum mismatch')
        with np.load(path, allow_pickle=False) as data:
            record = {key: data[key] for key in data.files}
        n = t['frames']
        shapes = dict(head=(n,), progress=(n,), state=(n,7), nominal=(n,7), counter=(n,7),
                      action=(n,12), nominal_action=(n,12), counter_action=(n,12))
        if any(record[k].shape != shape or not np.isfinite(record[k]).all() for k, shape in shapes.items()):
            raise ValueError('invalid demonstration data')
        record['profile'] = np.full(n, t['profile'])
        records.append(record)
    return {k: np.concatenate([record[k] for record in records]) for k in records[0]}


def train(directory: Path, samples: Path, phase_profile='line-8'):
    if phase_profile not in ('line-8', 'line-14', 'mean'):
        raise ValueError('unknown training phase profile')
    directory.mkdir(parents=True, exist_ok=False)
    data = read_samples(samples)
    torch.set_num_threads(1)
    actor = LevelGaitActor()
    units = actor.sensor_units.numpy()
    # Perturbing a single physical frame isolates the feedback term from phase.
    delta = (data['counter'] - data['nominal']) / units
    feedback = np.linalg.lstsq(delta, data['counter_action'] - data['nominal_action'], rcond=None)[0]
    with torch.no_grad():
        actor.feedback.weight.copy_(torch.from_numpy(feedback.T))
        errors = []
        for head in range(len(SIDES) * len(STAGES)):
            mask = data['head'] == head
            if phase_profile != 'mean':
                # Each demonstration has its own unloading and braking times.
                # Keep one timing profile coherent; both teach the feedback above.
                mask &= data['profile'] == phase_profile
            clock = torch.from_numpy(data['progress'][mask])
            basis = actor.basis(clock).numpy()
            # Both nominal and actual observations contribute to the phase target.
            observed = data['action'][mask] - (data['state'][mask] / units) @ feedback
            nominal = data['nominal_action'][mask] - (data['nominal'][mask] / units) @ feedback
            weights = np.linalg.lstsq(basis, (observed + nominal) / 2, rcond=1e-7)[0]
            actor.phase_weights[head].copy_(torch.from_numpy(weights))
            fitted = actor(head, clock.float(), torch.from_numpy(data['state'][mask]).float()).numpy()
            errors.append(fitted.clip(-1, 1) - data['action'][mask])
    path = directory/'actor.pt'
    actor.save(path)
    LevelGaitActor.load(path)
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), root/'core/locomotion/level_gait.py',
               root/'evolution/experiments/single_step_teacher.py',
               root/'artifacts/reports/nb12/demonstrations/collect.py']
    manifest = dict(method='supervised radial-basis phase network and learned body-feedback projection',
                    model_sha256=sha256(path), samples_sha256=sha256(samples/'samples.json'),
                    training_steps=[4,6], observed_frames=len(data['head']), profiles=['line-8','line-14'],
                    phase_profile=phase_profile, observed_action_rmse=float(np.sqrt(np.mean(np.concatenate(errors)**2))),
                    sources={str(p.relative_to(root)):sha256(p) for p in sources})
    write_json(directory/'training.json', manifest)
    return manifest
