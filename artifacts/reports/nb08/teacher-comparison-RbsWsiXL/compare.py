"""Paired diagnostic of the archived hand-coded teacher and frozen stepping actor."""
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(HERE.parent)]
import probe_teacher_robust as teacher
from scripts import evaluate_motion
from simulation.motion_env import MotionEnv

SOURCE_RUN = HERE.parent / 'phase-feedback-retry-QkYnQjku'
FROZEN = json.loads((SOURCE_RUN / 'frozen.json').read_text())
ACTOR = ROOT / FROZEN['selected']


class ObservedEnv(MotionEnv):
    """Observe the ordinary guarded environment after each successful physics tick."""
    def submit_motion(self, command):
        super().submit_motion(command)
        self.origin = self.data.qpos[:2].copy()
        self.energy = self.peak = 0.
        self.consecutive = [0, 0]
        self.sequence = []
        self.feet = [[g for g, side in self.robot.foot_geoms.items() if side == tag]
                     for tag in ('left', 'right')]

    def step(self, **kwargs):
        super().step(**kwargs)
        s = self.last_verified_sample.state
        self.energy += float(sum(abs(t * v) for t, v in zip(self.data.actuator_force, s.joint_velocity)) * .002)
        tilt = 2 * math.asin(min(1., math.hypot(*s.orientation[1:3])))
        self.peak = max(self.peak, tilt)
        if self.steps % 10 or tilt > .30 or s.base_height < .69:
            return
        for side, contact in enumerate((s.foot_contact.left, s.foot_contact.right)):
            height = min(self.data.geom_xpos[g, 2] - self.model.geom_size[g, 0] for g in self.feet[side])
            self.consecutive[side] = self.consecutive[side] + 1 if not contact and height >= .005 else 0
            if self.consecutive[side] == 5:
                self.sequence.append(side)

    def metrics(self, seed, failure):
        lifts = [self.sequence.count(side) for side in (0, 1)]
        displacement = float(np.linalg.norm(self.data.qpos[:2] - self.origin))
        passed = (failure is None and self.steps == 15000 and min(lifts) >= 2
                  and len(self.sequence) >= 4 and all(a != b for a, b in zip(self.sequence, self.sequence[1:]))
                  and displacement <= .15 and self.energy <= 500)
        return dict(seed=seed, steps=self.steps, failure=failure, lift_events=lifts, alternation=self.sequence,
                    displacement_m=displacement, mechanical_work_j=self.energy, peak_tilt_rad=self.peak, passed=passed)


def run_task(task):
    kind, seed = task
    env = ObservedEnv(f'comparison-{seed}')
    if kind == 'teacher':
        # Route only the teacher's simulator construction to the read-only observer.
        with patch.object(teacher, 'MotionEnv', return_value=env):
            result = teacher.trial((.85, .5, seed))
        failure = result['failure']
        if failure and failure != 'fall':
            failure = 'guardian: ' + failure
        row = env.metrics(seed, failure)
        assert row['steps'] == result['steps'] and row['lift_events'] == result['lifts']
        return row
    # Validate instrumentation against the official trial, loading the real neural actor.
    with patch.object(evaluate_motion, 'MotionEnv', return_value=env):
        official = evaluate_motion.trial((ACTOR, seed, 'feedback-v3'))
    observed = env.metrics(seed, official['failure'])
    for key in observed:
        if isinstance(observed[key], float):
            assert math.isclose(observed[key], official[key], rel_tol=1e-11, abs_tol=1e-11), key
        else:
            assert observed[key] == official[key], key
    return official


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    actor_file = SOURCE_RUN / 'candidate-unseen.json'
    actor_rows = json.loads(actor_file.read_text())
    plan = json.loads((SOURCE_RUN / 'plan.json').read_text())
    seeds = list(range(plan['unseen_paired_first_seed'], plan['unseen_paired_first_seed'] + plan['unseen_paired_count']))
    assert seeds == [r['seed'] for r in actor_rows] and sha(ACTOR) == FROZEN['sha256']
    check_seeds = [next(r['seed'] for r in actor_rows if r['passed'] == expected) for expected in (True, False)]
    jobs = [('check', s) for s in check_seeds] + [('teacher', s) for s in seeds]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_task, jobs))
    for row in results[:2]:
        assert row == next(r for r in actor_rows if r['seed'] == row['seed']), row['seed']
    teacher_rows = results[2:]
    summary = {name: dict(passed=sum(r['passed'] for r in rows), total=len(rows),
                          completed_30s=sum(r['steps'] == 15000 for r in rows),
                          guardian_stops=sum(bool(r['failure']) and r['failure'].startswith('guardian:') for r in rows))
               for name, rows in [('handcoded_feedback_teacher',teacher_rows),('frozen_neural_actor',actor_rows)]}
    report = dict(scope='paired flat MuJoCo diagnostic on the 16 reserved initial states; 30 seconds each',
                  teacher_parameters=dict(sway_factor=.85, angular_gain=.5), seeds=seeds,
                  actor=str(ACTOR.relative_to(ROOT)), actor_sha256=sha(ACTOR),
                  actor_trials=str(actor_file.relative_to(ROOT)), actor_trials_sha256=sha(actor_file),
                  teacher_source_sha256=sha(Path(teacher.__file__)), evaluator_source_sha256=sha(Path(evaluate_motion.__file__)),
                  observer_sha256=sha(Path(__file__)), reference_sha256=sha(HERE.parent/'reference_shallow_crouch.npz'),
                  replay_verified_seeds=check_seeds, summary=summary, teacher_trials=teacher_rows)
    with (HERE / 'comparison.json').open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(summary),flush=True)
