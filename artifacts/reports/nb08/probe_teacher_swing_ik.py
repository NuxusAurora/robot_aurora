"""Explicit classical offline teacher experiment. NEVER a neural/runtime qualification."""
import sys,json,math,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from core.locomotion.protocol import MotionCommand,MotionCorrection,SCALE
from simulation.motion_env import MotionEnv
from core.guardian.safety import SafetyTrip
from evolution.experiments.gait_reference import GaitReference

def trial(params):
 kp,kd,ka=params
 factor=.85
 with np.load(ROOT/'artifacts/reports/nb08/reference_clearance06.npz') as data:
  actions=data['actions'];positions=data['pelvis'].copy();positions[:,1]*=factor
 ik=GaitReference(period=12.,stride=0.,clearance=.06,sway=.12,transfer=.6,swing_start=.65,swing_duration=.3)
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
   offsets[[5,11]]+=np.clip(ka*roll+.1*state.angular_velocity[0],-.12,.12)
   offsets[[4,10]]+=np.clip(ka*pitch+.1*state.angular_velocity[1],-.12,.12)
   if env.data.time>=2.:
    swing=1-int((env.data.time-2.)/6.)%2
    _,targets=ik.targets(env.data.time)
    ik.data.qpos[:]=env.data.qpos
    body=ik.feet[swing];columns=ik.vindices[swing*6:swing*6+6]
    jp=np.zeros((3,ik.model.nv));jr=jp.copy()
    for _ in range(8):
     mujoco.mj_forward(ik.model,ik.data)
     rot=ik.data.xmat[body].reshape(3,3)
     angular=.5*sum((np.cross(rot[:,j],ik.rotations[swing][:,j]) for j in range(3)))
     err=np.r_[targets[swing]-ik.data.xpos[body],angular]
     mujoco.mj_jacBody(ik.model,ik.data,jp,jr,body)
     jac=np.r_[jp[:,columns],jr[:,columns]]
     dq=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-6,err)
     for q,d in zip(ik.qindices[swing*6:swing*6+6],dq):ik.data.qpos[q]+=np.clip(d,-.08,.08)
    offsets[swing*6:swing*6+6]=ik.data.qpos[ik.qindices[swing*6:swing*6+6]]-ik.initial[ik.qindices[swing*6:swing*6+6]]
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
 return {'kp':kp,'kd':kd,'ka':ka,'steps':env.steps,'failure':failure,'lifts':lifts,'xy':env.data.qpos[:2].tolist()}
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=list(pool.map(trial,[(p,.5,1.) for p in (2.,3.,4.)]))
 Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:print(row)
