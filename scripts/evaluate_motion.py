"""Independent stepping qualification; all counts and limits are fixed here, not in training."""
import argparse,json,sys,math,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from functools import partial
from datetime import datetime,timezone
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from core.locomotion.policy import MotionActor,MotionObservation
from core.locomotion.protocol import MotionCorrection,MotionCommand
from core.guardian.safety import SafetyTrip
from simulation.motion_env import MotionEnv
from simulation.terrains.catalog import TerrainSpec

POLICY='step-in-place-v1-30s-20seeds'
LOW_FRICTION_POLICY='step-in-place-low-friction-040-v1-30s-16seeds'
LOW_FRICTION_TERRAIN=TerrainSpec(friction=.4)
LOW_FRICTION_FIRST_SEED=6240000

def trial(task, *, terrain=None):
 path,seed,*protocol=task;torch.set_num_threads(1)
 feedback=bool(protocol and protocol[0] in ('feedback-v2','feedback-v3'))
 phase=bool(protocol and protocol[0]=='feedback-v3')
 if feedback:
  from core.locomotion.feedback_policy import FeedbackActor
  if phase:
   from core.locomotion.phase_policy import PhaseActor
   actor=PhaseActor.load(path)
  else:actor=FeedbackActor.load(path)
 else:actor=MotionActor.load(path)
 env=MotionEnv(f'motion-eval-{seed}') if terrain is None else MotionEnv(f'motion-eval-{seed}',terrain)
 rng=np.random.default_rng(seed)
 env.reset(0.,roll_rad=float(rng.uniform(-.003,.003)),pitch_rad=float(rng.uniform(-.003,.003)))
 env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
 previous=np.zeros(12);start=env.data.qpos[:3].copy()
 continuous=[0,0];flights=[0,0];alternation=[];energy=0.;peak=0.;failure=None
 foot_ids=[[g for g,s in env.robot.foot_geoms.items() if s==side] for side in ('left','right')]
 try:
  for decision in range(1500):
   if feedback:
    from core.locomotion.feedback_policy import FeedbackObservation
    if phase:
     from core.locomotion.phase_policy import PhaseObservation
     observation=PhaseObservation.encode(env,previous,env.data.time)
    else:observation=FeedbackObservation.encode(env,previous,env.data.time)
   else:observation=MotionObservation.encode(env.last_verified_sample,previous,env.data.time)
   correction=actor.predict(observation);previous=np.array(correction.unit)
   for _ in range(10):
    env.step(correction=correction)
    state=env.last_verified_sample.state
    energy+=float(sum(abs(t*v) for t,v in zip(env.data.actuator_force,state.joint_velocity))*.002)
    tilt=2*math.asin(min(1.,math.hypot(*state.orientation[1:3])));peak=max(peak,tilt)
    if tilt>.30 or state.base_height<.69:
     failure='fall';env.submit({'action':'emergency_stop','sequence_id':2});break
   if failure:break
   state=env.last_verified_sample.state
   for side,contact in enumerate((state.foot_contact.left,state.foot_contact.right)):
    height=min(env.data.geom_xpos[g,2]-env.model.geom_size[g,0] for g in foot_ids[side])
    continuous[side]=continuous[side]+1 if not contact and height>=.005 else 0
    if continuous[side]==5:
     flights[side]+=1;alternation.append(side)
 except SafetyTrip as error:failure='guardian: '+str(error)
 displacement=float(np.linalg.norm(env.data.qpos[:2]-start[:2]))
 reasons=[]
 if failure:reasons.append(failure)
 if env.steps!=15000:reasons.append('incomplete duration')
 if min(flights)<2:reasons.append('insufficient sustained lifts on both feet')
 if len(alternation)<4 or any(a==b for a,b in zip(alternation,alternation[1:])):reasons.append('nonalternating foot lifts')
 if displacement>.15:reasons.append('excessive displacement during stepping')
 if energy>500:reasons.append('mechanical work exceeds 500J')
 return {'seed':seed,'steps':env.steps,'failure':failure,'lift_events':flights,'alternation':alternation,
         'displacement_m':displacement,'mechanical_work_j':energy,'peak_tilt_rad':peak,'passed':not reasons,'reasons':reasons}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor', type=Path)
    parser.add_argument('--trials', type=int, help='Run the first N initial states of the selected suite')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--surface', choices=('standard', 'low-friction'), default='standard')
    parser.add_argument('--protocol', choices=('v1', 'feedback-v2', 'feedback-v3'), default='v1')
    args = parser.parse_args(argv)

    if args.surface == 'low-friction':
        policy, first_seed, required, terrain = LOW_FRICTION_POLICY, LOW_FRICTION_FIRST_SEED, 16, LOW_FRICTION_TERRAIN
    else:
        policy, first_seed, required, terrain = POLICY, 500000, 20, None
    count = required if args.trials is None else args.trials
    if not 1 <= count <= required or not 1 <= args.workers <= 8:
        parser.error('invalid bounded trial request')

    actor = args.actor.resolve()
    digest = hashlib.sha256(actor.read_bytes()).hexdigest()
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid4().hex[:8]
    output = ROOT / 'artifacts/reports/nb08' / ('evaluation-' + run_id)
    output.mkdir()
    tasks = [(actor, seed, args.protocol) for seed in range(first_seed, first_seed + count)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(partial(trial, terrain=terrain), tasks))
    if hashlib.sha256(actor.read_bytes()).hexdigest() != digest:
        raise RuntimeError('actor changed during motion evaluation')

    trials_path = output / 'trials.json'
    trials_path.write_text(json.dumps(rows, indent=2) + '\n')
    passed = sum(row['passed'] for row in rows)
    result = {
        'policy': policy, 'protocol': args.protocol, 'actor_sha256': digest,
        'trials': len(rows), 'passed_trials': passed,
        'qualified': len(rows) == required and passed == required,
        'trials_sha256': hashlib.sha256(trials_path.read_bytes()).hexdigest(),
    }
    if terrain is not None:
        result.update(terrain=terrain.model_dump(), first_seed=first_seed, required_trials=required)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(output)
    print(json.dumps(result))
    if not result['qualified']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
