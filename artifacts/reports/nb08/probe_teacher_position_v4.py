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
 kp,kd,factor=params
 with np.load(ROOT/'artifacts/reports/nb08/reference_clearance06.npz') as data:
  actions=data['actions'];positions=data['pelvis'].copy();positions[:,1]*=factor
 env=MotionEnv('offline-teacher');env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
 consecutive=[0,0];lifts=[0,0];failure=None
 try:
  for decision in range(1500):
   state=env.last_verified_sample.state
   w,x,y,z=state.orientation
   roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y));pitch=math.asin(np.clip(2*(w*y-z*x),-1,1))
   offsets=actions[decision]*SCALE
   error=env.data.qpos[:3]-positions[decision]
   target_v=(positions[decision+1]-positions[decision])/.02
   velocity=np.array(state.linear_velocity)-target_v
   cr=np.clip(-kp*error[1]-kd*velocity[1],-.22,.22)
   cp=np.clip(error[0]+.25*velocity[0],-.12,.12)
   offsets[[5,11]]+=cr;offsets[[1,7]]-=cr
   offsets[[4,10]]+=cp;offsets[[0,6]]-=cp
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
 return {'kp':kp,'kd':kd,'factor':factor,'steps':env.steps,'failure':failure,'lifts':lifts,'xy':env.data.qpos[:2].tolist()}
if __name__=='__main__':
 from evolution.experiments.gait_reference import GaitReference
 ref=GaitReference(period=12.,stride=0.,clearance=.06,sway=.12,transfer=.6,swing_start=.65,swing_duration=.3)
 actions=[];positions=[]
 for t in np.arange(0,30.02,.02):
  actions.append(ref.action(t));positions.append(ref.targets(t)[0])
 np.savez(ROOT/'artifacts/reports/nb08/reference_clearance06.npz',actions=actions,pelvis=positions)
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=list(pool.map(trial,[(p,.5,f) for p in (4.,6.,8.) for f in (.80,.85,.90)]))
 Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:print(row)
