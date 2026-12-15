"""Replay one successful teacher rollout verbatim on the paired initial states."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from compare import HERE, SOURCE_RUN, ObservedEnv, sha, teacher
from core.guardian.safety import SafetyTrip
from core.locomotion.protocol import MotionCommand, MotionCorrection


class Recorder(ObservedEnv):
    def step(self, *, correction):
        if self.steps % 10 == 0:
            self.commands.append(correction.unit)
        super().step(correction=correction)


def initialize(table):
    global ACTIONS
    ACTIONS = tuple(MotionCorrection.from_array(row) for row in table)


def replay(seed):
    env = ObservedEnv(f'fixed-trajectory-{seed}')
    rng = np.random.default_rng(seed)
    env.reset(roll_rad=float(rng.uniform(-.003,.003)), pitch_rad=float(rng.uniform(-.003,.003)))
    env.submit_motion(MotionCommand(action='step_in_place', timeout_steps=15000, sequence_id=1))
    failure = None
    try:
        for action in ACTIONS:
            for _ in range(10):
                env.step(correction=action)
                if env.peak > .3 or env.last_verified_sample.state.base_height < .69:
                    failure = 'fall'
                    env.submit({'action':'emergency_stop', 'sequence_id':2})
                    break
            if failure:
                break
    except SafetyTrip as error:
        failure = 'guardian: ' + str(error)
    return env.metrics(seed, failure)


if __name__ == '__main__':
    source_seed = 1000  # First teacher demonstration in the original training corpus.
    env = Recorder('recorded-teacher-reference')
    env.commands = []
    with patch.object(teacher, 'MotionEnv', return_value=env):
        original = teacher.trial((.85,.5,source_seed))
    reference = env.metrics(source_seed, original['failure'])
    assert reference['passed'] and len(env.commands) == 1500
    actions = np.array(env.commands, dtype=np.float64)
    plan = json.loads((SOURCE_RUN/'plan.json').read_text())
    seeds = list(range(plan['unseen_paired_first_seed'],plan['unseen_paired_first_seed']+plan['unseen_paired_count']))
    with ProcessPoolExecutor(max_workers=6, initializer=initialize, initargs=(actions,)) as pool:
        control, *rows = pool.map(replay, [source_seed,*seeds])
    assert control == reference, (control, reference)
    arm = dict(passed=sum(r['passed'] for r in rows), total=len(rows),
               completed_30s=sum(r['steps']==15000 for r in rows),
               guardian_stops=sum(bool(r['failure']) and r['failure'].startswith('guardian:') for r in rows))
    import hashlib
    report = dict(source_seed=source_seed, parameters=dict(sway_factor=.85,angular_gain=.5),
                  teacher_source_sha256=sha(Path(teacher.__file__)), replay_source_sha256=sha(Path(__file__)),
                  action_table_sha256=hashlib.sha256(actions.tobytes()).hexdigest(), source_replay_matched=control,
                  scope='fixed high-level joint corrections; the original low-level position servos and Guardian remain active',
                  summary=arm, trials=rows)
    with (HERE/'fixed-replay.json').open('x') as output:
        json.dump(report,output,indent=2)
        output.write('\n')
    print(json.dumps(arm),flush=True)
