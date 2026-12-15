"""Diagnostic stop holds from three phases on a fresh initial state."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
run = Path(__file__).resolve().parent
root = run.parents[3]
sys.path.insert(0, str(root))
from core.locomotion.phase_policy import PhaseActor, PhaseObservation
from core.locomotion.protocol import MotionCommand
from core.guardian.safety import SafetyTrip
from simulation.motion_env import MotionEnv
import torch

def probe(decisions):
    torch.set_num_threads(1)
    actor = PhaseActor.load(root/json.loads((run.parent/'status.json').read_text())['best_full_evaluation']['actor'])
    env = MotionEnv('stop-probe')
    rng = np.random.default_rng(820002)
    env.reset(roll_rad=rng.uniform(-.003,.003), pitch_rad=rng.uniform(-.003,.003))
    env.submit_motion(MotionCommand(action='step_in_place', timeout_steps=15000, sequence_id=1))
    previous = np.zeros(12)
    failure = None
    submitted = False
    try:
        for _ in range(decisions):
            action = actor.predict(PhaseObservation.encode(env, previous, env.data.time))
            previous = np.array(action.unit)
            for _ in range(10):
                env.step(correction=action)
        env.submit(dict(action='stand', parameters=dict(timeout_steps=2000), sequence_id=2))
        for _ in range(1000):
            env.step()
        env.submit(dict(action='stop', sequence_id=3))
        submitted = True
        for _ in range(1000):
            env.step()
    except SafetyTrip as error:
        failure = str(error)
    state = env.last_verified_sample.state
    return dict(stop_at_s=decisions*.02, submitted=submitted, steps=env.steps, failure=failure,
                final_height_m=state.base_height, final_contact=state.foot_contact.model_dump())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(probe, (275,370,410)))
    (run/'parent_stand_then_stop.json').write_text(json.dumps(rows,indent=2))
