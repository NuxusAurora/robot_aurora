"""Offline kinematic curriculum search; results are not neural policy qualification."""
import sys,json,multiprocessing,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from simulation.motion_env import MotionEnv
from core.locomotion.protocol import MotionCommand,MotionCorrection
from evolution.experiments.gait_reference import GaitReference
from core.guardian.safety import SafetyTrip

def trial(parameters):
 period,sway=parameters
 env=MotionEnv('reference');ref=GaitReference(period=period,stride=0.,sway=sway,clearance=.025)
 env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
 continuous=[0,0];events=[0,0];failure=None
 try:
  for decision in range(1500):
   correction=MotionCorrection.from_array(ref.action(env.data.time))
   for _ in range(10):
    env.step(correction=correction)
    state=env.last_verified_sample.state
    if state.base_height<.69 or 2*math.asin(min(1.,math.hypot(*state.orientation[1:3])))>.30:
     failure='fall';break
   if failure:break
   for i,contact in enumerate((state.foot_contact.left,state.foot_contact.right)):
    continuous[i]=continuous[i]+1 if not contact else 0
    if continuous[i]==5:events[i]+=1
 except SafetyTrip as e:failure=str(e)
 return {'period':period,'sway':sway,'steps':env.steps,'failure':failure,'events':events}
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=list(pool.map(trial,[(p,s) for p in (12.,14.) for s in (.085,.09,.095,.10)]))
 Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:print(row)
