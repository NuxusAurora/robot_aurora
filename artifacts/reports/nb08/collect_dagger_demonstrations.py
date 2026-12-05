"""Explicit classical offline teacher experiment. NEVER a neural/runtime qualification."""
import sys,json,math,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from core.locomotion.protocol import MotionCommand,MotionCorrection,SCALE
from simulation.motion_env import MotionEnv
from core.guardian.safety import SafetyTrip
from core.locomotion.feedback_policy import FeedbackObservation,FeedbackActor

def trial(params):
 factor,ka,seed=params
 actor=FeedbackActor.load(ROOT/"evolution/candidates/distilled-support-20261205T004638Z-10fa5112/actor.pt")
 placement=.5
 kp,kd=3.,.5
 with np.load(ROOT/'artifacts/reports/nb08/reference_shallow_crouch.npz') as data:
  actions=data['actions'];positions=data['pelvis'].copy();positions[:,1]*=factor
 env=MotionEnv('offline-teacher');rng=np.random.default_rng(seed);env.reset(roll_rad=float(rng.uniform(-.003,.003)),pitch_rad=float(rng.uniform(-.003,.003)));env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
 consecutive=[0,0];lifts=[0,0];failure=None;observations=[];labels=[];previous=np.zeros(12)
 try:
  for decision in range(1500):
   observation=FeedbackObservation.encode(env,previous,env.data.time)
   state=env.last_verified_sample.state
   w,x,y,z=state.orientation
   roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y));pitch=math.asin(np.clip(2*(w*y-z*x),-1,1))
   offsets=actions[decision]*SCALE
   desired=positions[decision].copy()
   fy=np.array([env.data.xpos[env.model.body(f'{side}_ankle_roll_link').id,1] for side in ('left','right')])
   desired[1]=(fy[0]+fy[1])/2+positions[decision,1]/.12*(fy[0]-fy[1])/2
   error=env.data.qpos[:3]-desired
   target_v=(positions[decision+1]-positions[decision])/.02
   target_v[1]*=(fy[0]-fy[1])/.24
   velocity=np.array(state.linear_velocity)-target_v
   cr=np.clip(-kp*error[1]-kd*velocity[1],-.22,.22)
   cp=np.clip(error[0]+.25*velocity[0],-.12,.12)
   offsets[[5,11]]+=cr;offsets[[1,7]]-=cr
   offsets[[4,10]]+=cp;offsets[[0,6]]-=cp
   offsets[[5,11]]+=np.clip(ka*roll+.1*state.angular_velocity[0],-.12,.12)
   offsets[[4,10]]+=np.clip(ka*pitch+.1*state.angular_velocity[1],-.12,.12)
   if env.data.time>=2.:
    phase=(env.data.time-2.)/6.
    swing=1-int(phase)%2
    u=phase%1
    weight=np.clip((u-.6)/.1,0.,1.)*np.clip((1.-u)/.05,0.,1.)
    actual_y=env.data.xpos[env.model.body(('left','right')[swing]+'_ankle_roll_link').id,1]
    target_y=.118506455*(1 if swing==0 else -1)
    delta=np.clip(placement*(target_y-actual_y)/.7,-.1,.1)*weight
    offsets[6*swing+1]+=delta;offsets[6*swing+5]-=delta
   correction=MotionCorrection.from_array(np.clip(offsets/SCALE,-1,1))
   observations.append(observation.values);labels.append(correction.unit)
   execution=actor.predict(observation);previous=np.array(execution.unit)
   for _ in range(10):
    env.step(correction=execution)
    state=env.last_verified_sample.state
    if state.base_height<.69 or 2*math.asin(min(1.,math.hypot(*state.orientation[1:3])))>.30:
     failure='fall';break
   if failure:break
   for side,contact in enumerate((state.foot_contact.left,state.foot_contact.right)):
    height=min(env.data.geom_xpos[g,2]-env.model.geom_size[g,0] for g,which in env.robot.foot_geoms.items() if which==('left','right')[side])
    consecutive[side]=consecutive[side]+1 if not contact and height>=.005 else 0
    if consecutive[side]==5:lifts[side]+=1
 except SafetyTrip as error:failure=str(error)
 with (ROOT/f'artifacts/reports/nb08/teacher-demonstrations-v2/seed-{seed}.npz').open('xb') as stream:
  np.savez(stream,observations=np.asarray(observations,dtype=np.float32),actions=np.asarray(labels,dtype=np.float32))
 return {'factor':factor,'ka':ka,'seed':seed,'steps':env.steps,'failure':failure,'lifts':lifts,'xy':env.data.qpos[:2].tolist()}
if __name__=='__main__':
 (ROOT/'artifacts/reports/nb08/teacher-demonstrations-v2').mkdir(exist_ok=False)
 for path in (ROOT/'artifacts/reports/nb08/teacher-demonstrations-v1').glob('seed-*.npz'):
  shutil.copyfile(path,ROOT/'artifacts/reports/nb08/teacher-demonstrations-v2'/path.name)
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=list(pool.map(trial,[(.85,.5,1010+i) for i in range(8)]))
 Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:print(row)
