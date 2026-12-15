"""Guarded direct shooting with finite-difference sensitivities of verified trajectories."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

import shoot
from shoot import FILE, SCALE3, Runner
from core.memory.missions import write_json


def sample(args):
    w,end = args
    r = shoot.engine.run(w,end,True)
    rows = np.array(r.pop('rows'))
    n = end - 250 - 10 * shoot.engine.prefix
    if not len(rows):
        raise RuntimeError('invalid snapshot at the optimization prefix')
    # Every group records the largest observed speed in the group, including
    # the actual terminal violation when the Guardian halted that rollout.
    speed = np.empty(n)
    speed[:len(rows)] = rows[:,20]
    speed[len(rows):] = max(2.01,r['end_speed'])
    boundaries = np.arange(0,n,6)
    v = np.maximum.reduceat(speed,boundaries)
    last = rows[-1]
    f = np.r_[r['raw']*1000., r['drift'], last[1], last[4], 2*last[3], last[21],
              r['land_vz'], v]
    return f, r


def applied(w,prefix,end):
    r = Runner(w,prefix,71311).run(w,end,True)
    p=w.copy()
    for row in r['rows']:
        tick = row[0]
        if tick < 1250 and (tick-250)%10==9:
            p[(tick-250)//10] = row[14:17]
    return p


def utility(f, r, end):
    return (f[0] - .4*abs(f[3]) - .22*abs(f[4]) - .055*abs(f[5]) -
            75.*max(0.,r['drift']-.045) - .14*r['corrective'] -
            (2.+(end-r['steps'])*.025 if r['trip'] else 0.))


def optimize(label,source,prefix,end,seed,iterations,workers):
    path=FILE/label
    path.mkdir(exist_ok=True)
    dest=path/'current.json'
    rng=np.random.default_rng(seed)
    w0=np.array(json.loads((FILE/source).read_text())['angles'])
    n_frames=min(100,(end-250+9)//10)
    if dest.exists():
        s=json.loads(dest.read_text())
        w=np.array(s['angles'])
        rng.bit_generator.state=s['rng']
        start=s['iteration']+1
        radius=s['radius']
    else:
        w=applied(w0,prefix,end)
        start=0
        radius=.006
    grid=np.arange(prefix,n_frames)
    with ProcessPoolExecutor(workers, initializer=shoot.init, initargs=(w0,prefix,71311)) as pool:
        f,r=pool.submit(sample,(w,end)).result()
        score=utility(f,r,end)
        for it in range(start,iterations):
            step=2
            centers=list(range(prefix+it%step,n_frames,step))
            width=rng.uniform(.8,2.7) if it%4 else 4.
            basis=np.array([np.exp(-.5*((grid-c)/width)**2) for c in centers])
            dirs=[]
            for b in basis:
                for axis in range(3):
                    d=np.zeros_like(w)
                    d[prefix:n_frames,axis]=b
                    dirs.append(d)
            D=np.array(dirs)
            eps=rng.uniform(.00018,.00055)
            sign=rng.choice([-1,1],len(D))
            trials=[np.clip(w+eps*t*d,-SCALE3,SCALE3) for t,d in zip(sign,D)]
            perturbed=list(pool.map(sample,[(p,end) for p in trials],chunksize=1))
            J=(np.array([d[0] for d in perturbed])-f).T/(eps*sign)
            # Box-constrained linear model of speed and drift, plus a trust
            # region on the output trajectory. All candidate steps are replayed.
            M=np.concatenate([J[7:],J[1:2]*40])
            limits=np.r_[np.maximum(1.975,f[7:]-.012),max(.044,f[1]-.001)*40]
            base=np.r_[f[7:],f[1]*40]
            A=M*radius
            margin=limits-base
            gradient=J[0]-.4*np.sign(f[3])*J[3]-.22*np.sign(f[4])*J[4]-.055*np.sign(f[5])*J[5]
            gradient*=radius
            cost=lambda x: float(-gradient@x+.07*(x@x))
            jac=lambda x: -gradient+.14*x
            ans=minimize(cost,np.zeros(len(D)),method='SLSQP',jac=jac,bounds=[(-1.,1.)]*len(D),
                         constraints=[dict(type='ineq',fun=lambda x:margin-A@x,jac=lambda _: -A)],
                         options=dict(maxiter=45,ftol=1e-7))
            offsets=np.tensordot(ans.x*radius,D,axes=1)
            steps=[np.clip(w+alpha*offsets,-SCALE3,SCALE3) for alpha in [1.,.75,.5,.3,.15,1.3,1.7]]
            new=list(pool.map(sample,[(p,end) for p in steps]))
            all_p=steps+trials
            all_r=new+perturbed
            best=max(range(len(all_r)),key=lambda i:utility(*all_r[i],end))
            value=utility(*all_r[best],end)
            if value>score+1e-8:
                w=all_p[best]
                f,r=all_r[best]
                score=value
                radius=np.clip(radius*(1.22 if best<2 else .84 if best==4 else 1.015),.00065,.035)
            else:
                radius=max(.00065,radius*.72)
            state=dict(angles=w.tolist(),metrics=r,features=f[:7].tolist(),score=score,radius=float(radius),
                       iteration=it,rng=rng.bit_generator.state)
            write_json(dest,state)
            if it%3==0 or it+1==iterations:
                print(it,round(f[0],4),r['steps'],r['corrective'],np.round(f[1:7],3).tolist(),round(radius,5),flush=True)
            if (r['steps']==end and not r['trip'] and r['peak']>.0053 and not r['corrective']
                    and r['drift']<.048 and r['flights']==1):
                write_json(path/'prefix-pass.json', state)
                break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('source')
    for key in ['prefix','end','seed','iterations','workers']:
        p.add_argument(key,type=int)
    optimize(**vars(p.parse_args()))
