"""Explicit classical offline teacher experiment. NEVER a neural/runtime qualification."""
import sys,json,math,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from core.locomotion.protocol import MotionCommand,MotionCorrection,SCALE
from simulation.motion_env import MotionEnv
from core.guardian.safety import SafetyTrip

def trial(params):
 kp,kd=params
 with np.load(ROOT/'artifacts/reports/nb08/reference_slow_transfer.npz') as data:actions=data['actions']
 env=MotionEnv('offline-teacher');env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
 consecutive=[0,0];lifts=[0,0];failure=None
 try:
  for decision in range(1500):
   state=env.last_verified_sample.state
   w,x,y,z=state.orientation
   roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y));pitch=math.asin(np.clip(2*(w*y-z*x),-1,1))
   offsets=actions[decision]*SCALE
   offsets[[5,11]]+=np.clip(kp*roll+kd*state.angular_velocity[0],-.1,.1)
   offsets[[4,10]]+=np.clip(kp*pitch+kd*state.angular_velocity[1],-.1,.1)
   correction=MotionCorrection.from_array(np.clip(offsets/SCALE,-1,1))
   for _ in range(10):
    env.step(correction=correction)
    state=env.last_verified_sample.state
    if state.base_height<.69 or 2*math.asin(min(1.,math.hypot(*state.orientation[1:3])))>.30:
     failure='fall';break
   if failure:break
   for side,contact in enumerate((state.foot_contact.left,state.foot_contact.right)):
    consecutive[side]=consecutive[side]+1 if not contact else 0
    if consecutive[side]==5:lifts[side]+=1
 except SafetyTrip as error:failure=str(error)
 return {'kp':kp,'kd':kd,'steps':env.steps,'failure':failure,'lifts':lifts,'xy':env.data.qpos[:2].tolist()}
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=list(pool.map(trial,[(p,d) for p in (.5,1.,1.5) for d in (.1,.2)]))
 Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:print(row)
