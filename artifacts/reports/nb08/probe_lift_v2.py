import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from simulation.motion_env import MotionEnv
from core.locomotion.protocol import MotionCommand,MotionCorrection
from evolution.experiments.gait_reference import GaitReference
from core.guardian.safety import SafetyTrip

def main():
 env=MotionEnv('reference-probe');ref=GaitReference(period=12.,stride=0.,sway=.11,clearance=.03)
 env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
 rows=[]
 try:
  for decision in range(1500):
   action=MotionCorrection.from_array(ref.action(env.data.time))
   for _ in range(10):env.step(correction=action)
   if decision%25==0:
    s=env.last_verified_sample
    rows.append({'t':env.data.time,'height':s.state.base_height,'xy':env.data.qpos[:2].tolist(),'contact':s.state.foot_contact.model_dump(),'loads':s.foot_normal_force_n.model_dump()})
 except SafetyTrip as e:print('SafetyTrip',str(e))
 print('steps',env.steps,'state',rows[-3:])
 Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
