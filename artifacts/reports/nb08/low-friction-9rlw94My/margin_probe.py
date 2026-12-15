"""Measure physical joint speeds while choosing an offline low-friction teacher."""
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

import quasistatic
from quasistatic import HERE, ObservedEnv, TerrainSpec


class SpeedObserver(ObservedEnv):
    def step(self, **kwargs):
        try:
            super().step(**kwargs)
        finally:
            speeds = np.abs(self.data.qvel[self.robot.dof_indices])
            axis = int(speeds.argmax())
            if speeds[axis] > self.peak_speed:
                self.peak_speed = float(speeds[axis])
                self.peak_joint = self.robot.joints[axis]['name']
                self.peak_step = self.steps

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.peak_speed, self.peak_joint, self.peak_step = 0., None, 0


def measure(job):
    ref, params, seed = job
    env = SpeedObserver('offline-speed-measurement', TerrainSpec(friction=.4))
    with patch.object(quasistatic, 'ObservedEnv', return_value=env):
        row = quasistatic.rollout((ref, params, seed, None))
    return dict(row, peak_speed_rad_s=env.peak_speed, peak_joint=env.peak_joint, peak_step=env.peak_step)


def ranking(rows):
    passed = sum(row['passed'] for row in rows)
    peak_speed = max(row['peak_speed_rad_s'] for row in rows)
    swing_height = min(h or 0. for row in rows for h in row['peaks_mm'])
    return passed, -peak_speed, swing_height


def main():
    plan = json.loads((HERE / 'margin-plan.json').read_text())
    refs = [HERE / (name + '.npz') for name in plan['teacher_candidates']]
    params = plan['teacher_parameters']
    seeds = plan['teacher_comparison_seeds']
    jobs = [(ref, params, seed) for ref in refs for seed in seeds]
    with ProcessPoolExecutor(max_workers=7) as pool, (HERE / 'margin-probes.jsonl').open('x') as raw:
        rows = []
        for row in pool.map(measure, jobs):
            rows.append(row)
            print(json.dumps(row), file=raw, flush=True)
    groups = [(ref, [r for r in rows if r['reference'] == ref.name]) for ref in refs]
    eligible = [(ref, group) for ref, group in groups if all(r['clipped_reference_frames'] == 0 for r in group)]
    ref, group = max(eligible, key=lambda item: ranking(item[1]))
    if not all(r['passed'] for r in group):
        raise ValueError('no reference completed all teacher comparison trials')
    with (HERE / 'margin-choice.json').open('x') as f:
        json.dump([[str(ref.relative_to(HERE)), params]], f)
    for ref, group in groups:
        print(ref.name, ranking(group), flush=True)


if __name__ == '__main__':
    main()
