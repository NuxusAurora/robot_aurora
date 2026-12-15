"""Offline whole-body reference for distilling a neural policy on a slippery floor."""
import argparse,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from evolution.experiments.gait_reference import GaitReference,smooth
from core.locomotion.protocol import SCALE,MotionCommand,MotionCorrection
from core.locomotion.feedback_policy import FeedbackObservation
from core.guardian.safety import SafetyTrip
from scripts.train_counterfactual_phase import offline_labels
from simulation.terrains.catalog import TerrainSpec
from collect import ObservedEnv

class Reference(GaitReference):
    def __init__(self,crouch,lift,sway,transfer,settle=2.):
        super().__init__(period=12.,stride=0,clearance=lift,sway=sway)
        self.crouch,self.transfer,self.settle=crouch,transfer,settle
    def coordinates(self,time):
        index=int(max(time-self.settle,0)//6)
        u=(max(time-self.settle,0)/6)%1
        direction=1 if index%2==0 else -1
        fraction=0. if time<self.settle else smooth(u/self.transfer)
        previous=0. if index==0 else -direction
        shift=previous+(direction-previous)*fraction
        swing=np.sin(np.pi*np.clip((u-self.transfer-.02)/(1-self.transfer-.06),0,1))**2 if time>=self.settle else 0.
        return shift,1-index%2,swing
    def targets(self,time):
        shift,side,swing=self.coordinates(time)
        p=self.initial[:3].copy(); feet=[v.copy() for v in self.origins]
        p[1]+=self.sway*shift
        p[2]-=self.crouch*smooth(time/self.settle)+(self.sway*shift)**2/(2*.64)
        feet[side][2]+=self.clearance*swing
        return p,feet

def generate(path,crouch,lift,sway,transfer):
    ref=Reference(crouch,lift,sway,transfer)
    m,d=ref.model,ref.data
    times=np.arange(1501)*.02
    poses=[];pelvis=[];coms=[];fractions=[];goal_feet=[];error=0.
    for t in times:
        ref.action(t);mujoco.mj_forward(m,d)
        p,feet=ref.targets(t)
        poses.append(d.qpos.copy());pelvis.append(p);coms.append(d.subtree_com[0].copy());goal_feet.append(feet)
        error=max(error,max(float(np.linalg.norm(d.xpos[b]-f)) for b,f in zip(ref.feet,feet)))
        phase,_,_=ref.coordinates(t)
        fractions.append(.5+.5*phase)
    poses,pelvis,coms,goal_feet=map(np.asarray,(poses,pelvis,coms,goal_feet))
    velocities=np.zeros((len(times),m.nv))
    for i in range(1,len(times)-1):
        mujoco.mj_differentiatePos(m,velocities[i],.04,poses[i-1],poses[i+1])
    velocities[-1]=velocities[-2]
    accel=np.gradient(velocities,.02,axis=0)
    com_accel=np.gradient(np.gradient(coms,.02,axis=0),.02,axis=0)
    mass=m.body_mass.sum(); tau=[]; outside=0
    for i in range(len(times)):
        d.qpos[:]=poses[i];d.qvel[:]=velocities[i];mujoco.mj_forward(m,d)
        dyn=np.empty(m.nv)
        mujoco.mj_mulM(m,d,dyn,accel[i])
        dyn+=d.qfrc_bias-d.qfrc_passive
        force=mass*(com_accel[i]-m.opt.gravity)
        zmp=coms[i,:2]-coms[i,2]*force[:2]/force[2]
        shares=np.array([fractions[i],1-fractions[i]])
        centers=goal_feet[i,:,:2]; offset=zmp-shares@centers
        outside+=int(abs(offset[1])>.03 or offset[0]<-.05 or offset[0]>.12)
        for side,(body,share) in enumerate(zip(ref.feet,shares)):
            point=np.r_[centers[side]+offset,0.]
            jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,point,body)
            dyn-=jp.T@(share*force)
        tau.append(dyn[ref.vindices].copy())
    tau=np.asarray(tau)
    kp=m.actuator_gainprm[:12,0];kd=-m.actuator_biasprm[:12,2]
    posture=(poses[:,ref.qindices]-ref.initial[ref.qindices])/SCALE
    gravity=tau/(kp*SCALE)
    damping=kd*velocities[:,ref.vindices]/(kp*SCALE)
    # The archived feedback rule expresses pelvis Y as a fraction of the foot span.
    pelvis[:,1]*=.24/(.85*(ref.origins[0][1]-ref.origins[1][1]))
    with path.open('xb') as f:np.savez(f,posture=posture,gravity=gravity,damping=damping,pelvis=pelvis,com=coms)
    print(path.name,'IK_max_mm',1000*error,'unreachable_CoP_frames',outside,'peak_raw_bounds',np.max(abs(posture),axis=0).round(2).tolist(),'with_compensation',np.max(abs(posture+gravity+damping),axis=0).round(2).tolist(),flush=True)

def targets(path,gravity,damping,lateral):
    with np.load(path) as d:
        unbounded=d['posture']+gravity*d['gravity']+damping*d['damping'];p=d['pelvis'].copy()
    p[:,1]*=lateral
    return np.clip(unbounded,-1,1),p,int(np.count_nonzero(np.amax(abs(unbounded),axis=1)>1))

def rollout(job):
    path,params,seed,save=job
    a,p,clipped=targets(path,*params)
    e=ObservedEnv('offline-quasistatic',TerrainSpec(friction=.4))
    g=np.random.default_rng(seed);e.reset(roll_rad=float(g.uniform(-.003,.003)),pitch_rad=float(g.uniform(-.003,.003)))
    e.submit_motion(MotionCommand(action='step_in_place',timeout_steps=15000,sequence_id=1))
    f=None;prev=np.zeros(12);obs=[];labels=[];heights=[];contact=[]
    try:
        for i in range(1500):
            x=FeedbackObservation.encode(e,prev,e.data.time).values
            action=offline_labels(np.asarray(x)[None,:],np.array([i]),a,p)[0]
            corr=MotionCorrection.from_array(action);prev=action
            if save:obs.append(x);labels.append(action)
            for _ in range(10):
                e.step(correction=corr)
                if e.peak>.30 or e.last_verified_sample.state.base_height<.69:
                    f='fall';e.submit({'action':'emergency_stop','sequence_id':2});break
            heights.append([min(e.data.geom_xpos[g,2]-e.model.geom_size[g,0] for g in foot) for foot in e.feet])
            c=e.last_verified_sample.state.foot_contact;contact.append((c.left,c.right))
            if f:break
    except SafetyTrip as trip:f='guardian: '+str(trip)
    if save:
        with (save/f'seed-{seed}.npz').open('xb') as z:np.savez_compressed(z,observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(labels,dtype=np.float32),sole_height_m=np.asarray(heights),contact=np.asarray(contact))
    row=e.metrics(seed,f);h=np.asarray(heights)
    row.update(reference=path.name,parameters=params,clipped_reference_frames=clipped,
               peaks_mm=[round(1000*float(h[i:i+300,1-k%2].max()),2) if len(h)>i else None for k,i in enumerate((100,400,700,1000))])
    return row

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    g=sub.add_parser('generate');g.add_argument('directory',type=Path);g.add_argument('choices',type=Path)
    s=sub.add_parser('sample');s.add_argument('result',type=Path);s.add_argument('choices',type=Path);s.add_argument('--first',type=int,default=6101000);s.add_argument('--count',type=int,default=1);s.add_argument('--save',type=Path)
    p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    choices=json.loads(args.choices.read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.mode=='generate':
            args.directory.mkdir()
            fs=[pool.submit(generate,args.directory/(name+'.npz'),*v) for name,v in choices.items()]
            for f in fs:f.result()
        else:
            if args.save:
                assert len(choices)==1
                args.save.mkdir()
                path,params=choices[0];a,pelvis,_=targets(HERE/path,*params)
                with (args.save/'reference.npz').open('xb') as f:np.savez(f,actions=a,pelvis=pelvis)
            jobs=[(HERE/path,params,seed,args.save) for path,params in choices for seed in range(args.first,args.first+args.count)]
            with args.result.open('x') as f:
                for r in pool.map(rollout,jobs):
                    print(json.dumps(r),file=f,flush=True);print(r['reference'],r['parameters'],r['steps'],r['alternation'],r['failure'],r['peaks_mm'],flush=True)
if __name__=='__main__':main()
