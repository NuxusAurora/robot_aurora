"""Offline training trajectories with a wider swing; the deployed policy is a PhaseActor."""
import argparse,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from collect import HERE,ROOT,ObservedEnv
from core.locomotion.feedback_policy import FeedbackObservation
from core.locomotion.protocol import MotionCommand,MotionCorrection,SCALE
from core.guardian.safety import SafetyTrip
from scripts.train_counterfactual_phase import offline_labels
from simulation.terrains.catalog import TerrainSpec

def reference(transfer,on,off,amp,factor):
    if not (0<transfer<=on<off<=1 and 0<amp<=1.05):
        raise ValueError('invalid time or swing amplitude')
    with np.load(HERE.parent/'reference_shallow_crouch.npz') as archive:
        old,positions=archive['actions'],archive['pelvis']
    target=old.copy(); pelvis=positions.copy()
    for frame in range(100,1501):
        index,u=divmod(frame-100,300); u/=300
        start=100+300*(0 if index==0 else 1+(index-1)%2)
        source=start+min(u/transfer,1)*180
        j=int(source); m=source-j
        target[frame]=(1-m)*old[j]+m*old[j+1]
        pelvis[frame]=(1-m)*positions[j]+m*positions[j+1]
        side=1-index%2
        axes=slice(6*side,6*side+6)
        pulse=np.sin(np.pi*np.clip((u-on)/(off-on),0,1))**2
        target[frame,axes] += amp*pulse*(old[start+240,axes]-old[start+186,axes])
    pelvis[:,1] *=factor/.85
    if not np.isfinite(target).all() or np.max(abs(target))>1.000001:
        raise ValueError('offline reference out of bounds')
    return target,pelvis

def rollout(task):
    params,seed,save=task
    traj,pelvis=reference(*params)
    env=ObservedEnv('offline-wider-swing',TerrainSpec(friction=.4))
    rng=np.random.default_rng(seed);env.reset(roll_rad=float(rng.uniform(-.003,.003)),pitch_rad=float(rng.uniform(-.003,.003)))
    env.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
    actual=sorted({float(c.friction[0]) for c in env.data.contact if env.robot.floor in c.geom})
    assert actual==[.4]
    prev=np.zeros(12);obs=[];labels=[];heights=[];contacts=[];failure=None
    try:
        for i in range(1500):
            x=FeedbackObservation.encode(env,prev,env.data.time)
            obs.append(x.values)
            a=offline_labels(np.asarray(x.values)[None,:],np.array([i]),traj,pelvis)[0]
            cmd=MotionCorrection.from_array(a);prev=a;labels.append(a)
            for _ in range(10):
                env.step(correction=cmd)
                if env.peak>.30 or env.last_verified_sample.state.base_height<.69:
                    failure='fall';env.submit({'action':'emergency_stop','sequence_id':2});break
            heights.append([min(env.data.geom_xpos[g,2]-env.model.geom_size[g,0] for g in foot) for foot in env.feet])
            contact=env.last_verified_sample.state.foot_contact
            contacts.append([contact.left,contact.right])
            if failure:break
    except SafetyTrip as trip:failure='guardian: '+str(trip)
    row=env.metrics(seed,failure)
    if save:
        with (save/f'seed-{seed}.npz').open('xb') as f:
            np.savez_compressed(f,observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(labels,dtype=np.float32),
                                sole_height_m=np.asarray(heights),contact=np.asarray(contacts))
    h=np.asarray(heights)
    for n,start in enumerate([100,400,700,1000]):
        side=1-n%2; section=h[start:start+300,side]
        row[f'swing{n+1}_peak_mm']=round(1000*float(np.max(section)),2) if len(section) else None
    row['parameters']=list(params);row['contact_friction']=actual
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('--grid',type=Path);p.add_argument('--params',type=float,nargs=5)
    p.add_argument('--save',type=Path);p.add_argument('--first',type=int,default=6100200);p.add_argument('--count',type=int,default=1);p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    choices=json.loads(args.grid.read_text()) if args.grid else [args.params]
    if args.save:
        assert len(choices)==1
        args.save.mkdir();a,q=reference(*choices[0])
        with (args.save/'reference.npz').open('xb') as f:np.savez(f,actions=a,pelvis=q)
    jobs=[(choice,s,args.save) for choice in choices for s in range(args.first,args.first+args.count)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.file.open('x') as f:
        for row in pool.map(rollout,jobs):
            print(json.dumps(row),file=f,flush=True);print(row['parameters'],row['steps'],row['lift_events'],row['alternation'],row['failure'],round(row['displacement_m'],3),flush=True)
