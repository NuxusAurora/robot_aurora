import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from evolution.experiments.single_step_teacher import reference_frames, desired_offsets
from evolution.experiments.gait_reference import GaitReference, smooth
from core.locomotion.protocol import MotionCorrection
from core.locomotion.footsteps import FootFrame
from core.evaluator.walking import WalkMeasurements,verdict
from simulation.walking import MotionEnv
from simulation.step_stop import ready_to_hold

DT=.02
class Ref(GaitReference):
    def __init__(self,n,L,T,*,sway=.117,tau=.27,crouch=.020,lift=.022,ds=.30,lead=1.8,tail=1.3,roll=.0,comp=1.,first='right',acc=1.,hipx=0.,brake=.0,ramp=0., preload=0.):
        super().__init__()
        self.first=first
        self.L,self.T,self.start,self.n=L,T,lead,n
        self.N=round((lead+n*T+tail)/DT)
        times=np.arange(self.N+1)*DT
        self.times=times
        zmp=np.zeros((len(times),2))
        feet=np.broadcast_to(self.origins,(len(times),2,3)).copy()
        shares=np.full(len(times),.5)
        for j in range(n):
            side=(int(first=='right')+j)%2
            start=lead+j*T
            u=(times-start)/T
            progress=np.clip((u-ds*.50)/(1-ds),0,1)
            advance=(L if j==0 else 2*L)
            feet[:,side,0]+=advance*smooth(progress)
            feet[:,side,2]+=lift * np.sin(np.pi*progress)**2
            pulse=smooth((u+ds/2)/ds)-smooth((u-1+ds/2-(brake/T if j==n-1 else 0))/ds)
            shares+=.5*(1 if side==1 else -1)*pulse
            zmp[:,0]+=roll*L*np.clip(u-.5,-.5,.5)*pulse
        self.shares=shares
        zmp[:,0]+=shares*feet[:,0,0]+(1-shares)*feet[:,1,0]
        zmp[:,1]=(2*shares-1)*sway
        def filter_signal(x):
            width=round(7*tau/DT)
            k=np.exp(-np.abs(np.arange(-width,width+1))*DT/tau); k/=sum(k)
            return np.convolve(np.pad(x,width,mode='edge'),k,mode='valid')
        p=np.broadcast_to(self.initial[:3],(len(times),3)).copy()
        p[:,0]+=filter_signal(zmp[:,0])-self.origins[0][0]
        p[:,0]+=hipx*smooth(times/lead)
        p[:,1]+=filter_signal(zmp[:,1])*comp
        p[:,2]-=crouch*smooth(times/(lead*.8)) + p[:,1]**2/(2*.64)
        self.p,self.f=p,feet
    def targets(self,t):
        i=round(t/DT)
        return self.p[i], self.f[i]
    def load_shift(self,t):
        return self.shares[round(t/DT)]*2-1

def run(c, detail=False):
    torch.set_num_threads(1)
    n=c.get('steps',4)
    first=c.get('first','right')
    opts={k:v for k,v in c.items() if k not in ('steps','feedback','id','stage','trace')}
    env=MotionEnv('flat-development'); m=WalkMeasurements(env)
    r=Ref(n,**opts)
    try: ref=reference_frames(r,decisions=r.N)
    except Exception as e: return {'c':c,'error':str(e)}
    rates=np.max(np.abs(np.diff(ref[0],axis=0))*np.tile([.5,.22,.3,.8,.5,.22],2)/DT,axis=0)
    env.submit(dict(action='stand',sequence_id=1,parameters=dict(timeout_steps=550)))
    for _ in range(500):env.step();m.observe(env)
    starts=[0]+[round((r.start+j*r.T)/DT) for j in range(1,n)]+[r.N]
    quiet=0; logs=[]; error=None; feedback=c.get('feedback',1); lastp=None
    try:
        for j in range(n):
            side=('left','right')[(int(first=='right')+j)%2]
            frame=FootFrame.measure(env,side,r.L)
            m.start_step(env,side)
            env.submit_motion(dict(action=f'step_{side}',sequence_id=j+2,timeout_steps=(starts[j+1]-starts[j])*10+1))
            for i in range(starts[j],starts[j+1]):
                obs=list(frame.observe(env,0)[3:])
                obs[0]=env.data.qpos[0]
                expected=np.r_[ref[1][i],0.,0.,ref[2][i],0.]
                features=expected+feedback*(np.asarray(obs)-expected)
                x=desired_offsets(np.array([[0.]*9+list(features)]),[i],ref)[0]
                act=MotionCorrection.from_array(np.clip(x,-1,1))
                for _ in range(10):
                    env.step(correction=act); m.observe(env)
                    quiet=quiet+1 if ready_to_hold(env.last_verified_sample.state) else 0
                if i%5==0 and detail:
                    s=env.last_verified_sample.state
                    logs.append([round(i*.02,2),j,*np.round(env.data.qpos[:3],4),*np.round(ref[1][i],4),*np.round(s.linear_velocity[:2],4),round(env.last_verified_sample.foot_normal_force_n.left,1),round(env.last_verified_sample.foot_normal_force_n.right,1)])
            m.end_step(env)
        if quiet<50: raise ValueError('end did not settle')
        env.submit(dict(action='stop',sequence_id=n+2));m.capture(env)
        for _ in range(1000):env.step();m.observe(env)
    except Exception as e: error=str(e)
    row=dict(seed=0,first_foot=first,requested_steps=n,interrupted=False,failure=error,**m.report(env))
    reason=verdict(row,n,first,r.L)
    phases=[]
    for p in row['phases']:
        phases.append([p['side'],p['support_loss_ticks'],round(p['support_drift_m']*1000,1),[(round(f['lead_m']*100,1),round(f['peak_m']*1000,1),f['clear_ticks']) for f in p['flights'] if f['peak_m']>=.005 or abs(f['airborne_dx_m'])>.015]])
    out=dict(c=c,passed=not reason,reasons=reason,s=row['completed_ticks']*.002,dx=round(row['pelvis_dx_m'],4),max_v=row['max_joint_speed'],phases=phases,rates=np.round(rates,2).tolist(),quiet=quiet)
    if detail:out['trace']=logs
    return out

if __name__=='__main__':
    from functools import partial
    if sys.argv[1]=='file': cases=[json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines() if l]
    else:
        cases=[dict(L=L,T=T,crouch=cr,sway=sw,tau=tau,comp=comp,ds=.28,lift=.020) for L,T,cr,sw,tau,comp in [
            (.16,1.6,.017,.117,.27,1.08),(.16,2.,.02,.117,.27,1.10),(.16,2.4,.018,.117,.27,1.05),(.16,1.6,.023,.112,.28,1.),(.16,1.8,.019,.105,.30,1.05),(.14,1.6,.016,.117,.27,1.08),(.18,1.6,.021,.114,.25,1.04),(.16,2.8,.02,.118,.28,1.04)]]
    with ProcessPoolExecutor(min(8,len(cases))) as pool:
        for out in pool.map(partial(run, detail='--trace' in sys.argv),cases):print(json.dumps(out),flush=True)
