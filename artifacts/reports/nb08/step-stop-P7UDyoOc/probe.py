"""Development-only comparison of offline stopping teachers from neural gait states."""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from core.guardian.safety import SafetyTrip
from core.locomotion.phase_policy import PhaseActor, PhaseObservation
from core.locomotion.protocol import MotionCommand, MotionCorrection, SCALE
from simulation.motion_env import MotionEnv
from simulation.terrains.catalog import TerrainSpec

PARENT = ROOT / 'evolution/candidates/low-friction-9rlw94My/rate/update-24000/actor.pt'

def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)

def measure(env):
    s = env.last_verified_sample.state
    return dict(xy=np.round(env.data.qpos[:2], 5).tolist(), height=round(s.base_height, 5),
                tilt=round(2*math.asin(min(1., math.hypot(*s.orientation[1:3]))), 5),
                v=round(math.hypot(*s.linear_velocity), 5), w=round(math.hypot(*s.angular_velocity), 5),
                joint=round(max(map(abs, s.joint_velocity)), 5),
                contact=[s.foot_contact.left,s.foot_contact.right])

def trial(job):
    seed, t, friction, mode = job
    torch.set_num_threads(1)
    env = MotionEnv('development-stop', TerrainSpec(friction=friction))
    rng=np.random.default_rng(seed)
    env.reset(roll_rad=rng.uniform(-.003,.003), pitch_rad=rng.uniform(-.003,.003))
    gait=PhaseActor.load(PARENT)
    env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
    previous=np.zeros(12)
    trace=[]
    stages=['gait']
    failure=None
    try:
        for _ in range(round(t/.02)):
            action=gait.predict(PhaseObservation.encode(env,previous,env.data.time))
            previous=np.array(action.unit)
            for _ in range(10):env.step(correction=action)
        start=previous.copy()
        trace.append(measure(env))
        stages.append('return')
        for i in range(80 if mode!='direct' else 0):
            u=smooth((i+1)/80)
            value=(1-u)*start
            action=MotionCorrection.from_array(value)
            for _ in range(10):env.step(correction=action)
            if i%10==9:trace.append(measure(env))
        env.submit(dict(action='stand',parameters=dict(timeout_steps=1500),sequence_id=2))
        stages.append('stand')
        for i in range(1000 if mode=='direct' else 200):env.step()
        trace.append(measure(env))
        env.submit(dict(action='stop',sequence_id=3))
        stages.append('stop')
        for i in range(1000):
            env.step()
            if i%100==99:trace.append(measure(env))
    except SafetyTrip as err:failure=str(err)
    return dict(seed=seed, t=t, friction=friction, mode=mode, steps=env.steps, failure=failure,
                stages=stages,trace=trace)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--times',type=float,nargs='+',default=[4.,6.6,9.4,12.6,17.6,23.8])
    p.add_argument('--modes',nargs='+',default=['fade'])
    p.add_argument('--frictions',type=float,nargs='+',default=[.4,.6])
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    jobs=[(7100000,t,mu,mode) for t in args.times for mu in args.frictions for mode in args.modes]
    with args.output.open('x') as f, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(trial,jobs):
            print(json.dumps(row),file=f,flush=True)
            print(row['t'],row['friction'],row['mode'],row['stages'][-1],row['failure'],row['trace'][-1:],flush=True)
