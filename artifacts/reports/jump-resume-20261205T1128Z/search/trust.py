"""Constrained trajectory search with paired guarded rollouts and a velocity margin."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import shoot
from shoot import FILE,SCALE3
from feasible import applied,sample
from core.memory.missions import write_json


def merit(f,r,end):
    overspeed = np.maximum(0.,f[7:]-1.945)
    return (min(5.75,f[0]) - .15*abs(f[3]) - .1*abs(f[4]) - .025*abs(f[5])
            - 24*overspeed.max() - np.sort(overspeed)[-4:].sum()*1.5
            - 130*max(0.,f[1]-.043) - .25*r['corrective']
            - (2+(end-r['steps'])*.008 if r['trip'] else 0))


def fit(label,source,prefix,end,seed,n,workers):
    w0=np.array(json.loads((FILE/source).read_text())['angles'])
    path=FILE/label
    path.mkdir(exist_ok=True)
    latest=path/'current.json'
    rng=np.random.default_rng(seed)
    start=0
    radius=.008
    if latest.exists():
        old=json.loads(latest.read_text())
        w=np.array(old['angles'])
        start=old['iteration']+1
        radius=old['radius']
        rng.bit_generator.state=old['rng']
    else:
        w=applied(w0,prefix,end)
    frames=min(100,(end-250+9)//10)
    grid=np.arange(prefix,frames)
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(w0,prefix,71311)) as pool:
        f,r=pool.submit(sample,(w,end)).result()
        score=merit(f,r,end)
        for it in range(start,n):
            if it%8==0:
                w=applied(w,prefix,end)
                f,r=pool.submit(sample,(w,end)).result()
                score=merit(f,r,end)
            stride=rng.choice([2,3,4])
            centers=np.arange(prefix+rng.integers(stride),frames,stride)
            width=rng.uniform(.6,2.0)*stride
            dirs=[]
            for c in centers:
                bump=np.exp(-.5*((grid-c)/width)**2)
                if rng.random()<.25:
                    bump=np.cumsum(bump)
                    bump/=bump[-1]
                for axis in range(3):
                    d=np.zeros_like(w)
                    d[prefix:frames,axis]=bump
                    dirs.append(d)
            D=np.array(dirs)
            eps=rng.uniform(.00008,.00023)
            pos=np.clip(w+eps*D,-SCALE3,SCALE3)
            neg=np.clip(w-eps*D,-SCALE3,SCALE3)
            trials=[*pos,*neg]
            out=list(pool.map(sample,[(p,end) for p in trials],chunksize=1))
            jac=[]
            for (fp,rp),(fm,rm) in zip(out[:len(D)],out[len(D):]):
                if rp['steps']<end and rm['steps']==end:
                    diff=(f-fm)/eps
                elif rm['steps']<end and rp['steps']==end:
                    diff=(fp-f)/eps
                else: diff=(fp-fm)/(2*eps)
                jac.append(diff)
            J=np.array(jac).T
            A=np.vstack([J[7:],J[1:2]*36])*radius
            base=np.r_[f[7:]-1.94,36*(f[1]-.041)]
            gradient=(J[0]-.15*np.sign(f[3])*J[3]-.1*np.sign(f[4])*J[4]-.025*np.sign(f[5])*J[5])*radius
            def fun(x):
                return -gradient@x[:-1]+.055*(x[:-1]@x[:-1])+28*x[-1]
            def grad(x):
                return np.r_[-gradient+.11*x[:-1],28.]
            B=np.column_stack([-A,np.ones(len(A))])
            x0=np.r_[np.zeros(len(D)),max(0.,base.max())+.0003]
            ans=minimize(fun,x0,jac=grad,method='SLSQP',bounds=[(-1.,1.)]*len(D)+[(0.,None)],
                         constraints=[dict(type='ineq',fun=lambda x:B@x-base,jac=lambda _:B)],
                         options=dict(ftol=1e-7,maxiter=60))
            d=np.tensordot(ans.x[:-1]*radius,D,axes=1)
            step_weights=[np.clip(w+a*d,-SCALE3,SCALE3) for a in (1.,.7,.42,.25,.12,.05,1.5,2.)]
            options=list(pool.map(sample,[(p,end) for p in step_weights]))+out
            arrays=step_weights+trials
            best=max(range(len(options)),key=lambda i:merit(*options[i],end))
            value=merit(*options[best],end)
            if value>score+1e-8:
                w=arrays[best]; f,r=options[best];score=value
                radius=np.clip(radius*(1.22 if best<2 else .85 if best in (4,5) else 1.),.0006,.03)
            else:
                radius=max(.0006,radius*.72)
            state=dict(angles=w.tolist(),metrics=r,features=f[:7].tolist(),iteration=it,score=score,
                       radius=float(radius),rng=rng.bit_generator.state)
            write_json(latest,state)
            if it%3==0 or it+1==n:
                print(it,round(f[0],3),round(max(f[7:]),4),r['steps'],r['corrective'],round(f[1],4),
                      round(f[6],3),round(radius,4),flush=True)
            if (r['peak']>=.00535 and r['steps']==end and not r['trip'] and r['drift']<=.047
                    and not r['corrective'] and r['flights']==1):
                write_json(path/'prefix-pass.json',state)
                break

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('source')
    for key in ['prefix','end','seed','n','workers']:
        p.add_argument(key,type=int)
    fit(**vars(p.parse_args()))
