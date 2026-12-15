"""Rebuild observed and perturbed training samples from the two archived teachers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from artifacts.reports.nb12.demonstrations.probe import Ref
from core.evaluator.walking import verdict
from core.locomotion.level_gait import STRIDE_M
from core.locomotion.protocol import MotionCorrection
from core.locomotion.single_step import CLOCK_SIZE
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.experiments.gait_reference import smooth
from evolution.experiments.single_step_teacher import desired_offsets, reference_frames
from simulation.level_gait import run_level_gait


class CaptureTeacher:
    def __init__(self, steps, first, config, terminal_bias_m=0.):
        ref = Ref(steps, first=first, **config)
        if not 0 <= terminal_bias_m <= .006:
            raise ValueError('terminal placement correction outside training range')
        if terminal_bias_m:
            swing = (int(first == 'right') + steps - 1) % 2
            phase = (ref.times - ref.start) / ref.T - (steps - 1)
            advance = terminal_bias_m * smooth((phase - config['ds']/2) / (1 - config['ds']))
            ref.f[:, swing, 0] += advance
            ref.p[:, 0] += advance / 2
        self.reference = reference_frames(ref, decisions=ref.N)
        self.reset_x = float(ref.initial[0])
        self.states, self.actions, self.origins, self.heads, self.progress = [], [], [], [], []

    def predict(self, phase, frame, state):
        index = len(self.actions)
        features = np.zeros((1, CLOCK_SIZE + 7))
        features[0, CLOCK_SIZE:] = state
        origin = phase.origin_m + self.reset_x
        features[0, CLOCK_SIZE] += origin
        action = desired_offsets(features, [index], self.reference)[0].clip(-1, 1)
        self.states.append(state)
        self.actions.append(action)
        self.origins.append(origin)
        self.heads.append(phase.head)
        self.progress.append(frame / (phase.frames - 1))
        return MotionCorrection.from_array(action)

    def samples(self, seed):
        _, positions, velocities = self.reference
        frames = np.arange(len(positions))
        nominal = np.zeros((len(frames), CLOCK_SIZE + 7))
        nominal[:, CLOCK_SIZE:CLOCK_SIZE+2] = positions
        nominal[:, CLOCK_SIZE+4:CLOCK_SIZE+6] = velocities
        counter = nominal.copy()
        counter[:, CLOCK_SIZE:] += np.random.default_rng(seed).normal(size=(len(frames), 7)) * (
            .004, .006, .012, .012, .016, .018, .03)
        labels = desired_offsets(nominal, frames, self.reference)
        counter_labels = desired_offsets(counter, frames, self.reference)
        nominal[:, CLOCK_SIZE] -= self.origins
        counter[:, CLOCK_SIZE] -= self.origins
        return dict(head=np.array(self.heads), progress=np.array(self.progress), state=np.array(self.states),
                    action=np.array(self.actions), nominal=nominal[:, CLOCK_SIZE:], nominal_action=labels,
                    counter=counter[:, CLOCK_SIZE:], counter_action=counter_labels)


def collect(case, directory, terminal_bias_m=0.):
    torch.set_num_threads(1)
    name, config, steps, first, seed = case
    teacher = CaptureTeacher(steps, first, config, terminal_bias_m)
    row = run_level_gait(teacher, steps, first)
    reasons = verdict(row, steps, first, STRIDE_M)
    if reasons:
        raise ValueError(f'training demonstration failed: {name} {steps} {first}: {reasons}')
    path = directory / f'{name}-{steps}-{first}.npz'
    with path.open('xb') as out:
        np.savez_compressed(out, **teacher.samples(seed))
    return dict(profile=name, steps=steps, first=first, seed=seed, file=path.name, sha256=sha256(path),
                frames=len(teacher.actions), pelvis_dx_m=row['pelvis_dx_m'], hold_ticks=row['hold_ticks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--terminal-bias-mm', type=int, choices=range(7), default=0)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    manifest = json.loads((source/'manifest.json').read_text())
    if any(sha256(source/name) != digest for name, digest in manifest['sha256'].items()):
        raise ValueError('archived teacher changed')
    args.directory.mkdir(parents=True, exist_ok=False)
    cases = [(name, p, steps, first, 120401 + i * 80 + steps * 2 + j)
             for i, (name, p) in enumerate(manifest['profiles'].items()) for steps in (4, 6)
             for j, first in enumerate(('right', 'left'))]
    with ProcessPoolExecutor(args.workers) as pool:
        traces = list(pool.map(partial(collect, directory=args.directory,
                                      terminal_bias_m=args.terminal_bias_mm/1000), cases))
    write_json(args.directory/'samples.json', dict(teacher_sha256=sha256(source/'probe.py'),
                                                  terminal_bias_mm=args.terminal_bias_mm, traces=traces))
    print(f'{len(traces)} validated demonstrations, {sum(r["frames"] for r in traces)} observed frames')


if __name__ == '__main__':
    main()
