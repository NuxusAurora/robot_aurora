"""Covariance matrix adaptation on bounded phase activations around lift-off and landing."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shoot
from shoot import FILE,SCALE3,Runner
from core.memory.missions import write_json


def quality(r,end,brake=False):
    h=min(5.9,1000*r['peak'])
    if brake:
        return -(1.8*max(0.,5.45-h) + 95*max(0.,r['drift']-.036)
                 + 2.8*abs(r['final_vx']) + abs(r['final_pitch']) + .25*abs(r['final_omega'])
                 + 7*abs(r['final_x']-.015) + 2.5*r['corrective']
                 + (4.+max(0,end-r['steps'])*.085 if r['trip'] or r['steps']<end else 0.))
    # Rank measured trajectories through the landing at a fixed horizon.
    penalty=100*max(0,r['drift']-.043)+.45*r['corrective']+.14*abs(r['vx'])
    if r['trip'] or r['steps']<end:
        penalty+=2.5+min(3.,max(0,end-r['steps'])*.055)+min(.6,max(0,r['end_speed']-2.))
    return h-penalty-3.*max(0,r['maxv']-1.97)


def search(label,source,seed,workers,gens,brake=False):
    path=FILE/label;path.mkdir(exist_ok=True)
    data=json.loads((FILE/source).read_text())
    base=np.array(data['angles'])
    take=data['metrics']['takeoff']
    ix=(take-250)//10
    prefix=ix-15
    end=take+(116 if brake else 69)
    last=min(100,ix+(14 if brake else 8))
    grid=np.arange(100)
    centers=ix+np.array([-14,-9,-6,-4,-2,0,1.5,3,4.5,6])
    widths=np.array([3.6,2.8,2.1,1.5,1.3,1.1,1.1,1.1,1.4,1.7])
    if brake:
        centers=np.r_[centers,ix+8,ix+11,ix+13]
        widths=np.r_[widths,2.,2.5,2.]
    b=np.exp(-.5*((grid[:,None]-centers)/widths)**2)
    b[:prefix]=0.;b[last+1:]=0.
    n=b.shape[1]*3
    lam=30;mu=lam//2
    weights=np.log(mu+.5)-np.log(np.arange(1,mu+1))
    weights/=weights.sum()
    eff=1./(weights@weights)
    cc=(4+eff/n)/(n+4+2*eff/n)
    cs=(eff+2)/(n+eff+5)
    c1=2/((n+1.3)**2+eff)
    cm=min(1-c1,2*(eff-2+1/eff)/((n+2)**2+eff))
    damp=1+2*max(0,((eff-1)/(n+1))**.5-1)+cs
    chi=np.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
    rng=np.random.default_rng(seed)
    mean=np.zeros(n); pc=np.zeros(n);ps=np.zeros(n);C=np.eye(n)
    sigma=.013; start=0; bestscore=-100.;best=None;stale=0
    latest=path/'checkpoint.json'
    if latest.exists():
        d=json.loads(latest.read_text())
        mean,pc,ps,C=map(np.array,[d['mean'],d['pc'],d['ps'],d['C']])
        sigma=d['sigma'];start=d['next'];rng.bit_generator.state=d['rng']
        best=d['best'];bestscore=best['score'];stale=d['stale']
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(base,prefix,71311)) as pool:
        for gen in range(start,gens):
            eig,V=np.linalg.eigh(C);sd=np.sqrt(np.maximum(eig,1e-9))
            z=rng.normal(size=(lam,n))
            y=(z*sd)@V.T
            x=mean+sigma*y
            if gen==0: x[0]=mean; y[0]=0.
            models=[np.clip(base+b@v.reshape(-1,3),-SCALE3,SCALE3) for v in x]
            results=list(pool.map(shoot.worker,[(w,end) for w in models],chunksize=1))
            scores=[quality(r,end,brake) for r in results]
            idx=np.argsort(scores)[::-1]
            order=idx[:mu]
            dmean=weights@y[order]
            mean+=sigma*dmean
            inv=(V/sd)@V.T
            ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*eff)*(inv@dmean)
            hsig=float(np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*(gen+1)))<(1.4+2/(n+1))*chi)
            pc=(1-cc)*pc+hsig*np.sqrt(cc*(2-cc)*eff)*dmean
            C=(1-c1-cm+(1-hsig)*c1*cc*(2-cc))*C+c1*np.outer(pc,pc)+cm*(y[order].T*weights)@y[order]
            sigma=float(np.clip(sigma*np.exp(cs/damp*(np.linalg.norm(ps)/chi-1)),.00015,.10))
            i=idx[0]; r=results[i];r.pop('rows')
            stale+=1
            if scores[i]>bestscore:
                bestscore=scores[i];stale=0
                best=dict(angles=models[i].tolist(),p=x[i].tolist(),metrics=r,score=bestscore,generation=gen,end=end)
                write_json(path/'best.json',best)
            if stale>45:
                mean=np.array(best['p']);pc*=0.;ps*=0.;C=(C+np.eye(n))*.5
                sigma=min(.025,max(.003,sigma*1.8));stale=0
            write_json(latest,dict(mean=mean.tolist(),pc=pc.tolist(),ps=ps.tolist(),C=C.tolist(),sigma=sigma,
                                   next=gen+1,best=best,stale=stale,rng=rng.bit_generator.state))
            if gen%10==0:print(gen,round(best['metrics']['peak']*1000,3),round(bestscore,3),round(sigma,5),flush=True)
            m=best['metrics']
            captured=(not brake or (abs(m['final_vx'])<.09 and abs(m['final_pitch'])<.14 and abs(m['final_omega'])<.6))
            if captured and m['peak']>.00525 and m['steps']==end and not m['trip'] and not m['corrective'] and m['drift']<(.044 if brake else .047):
                write_json(path/'prefix-pass.json',best);break
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('source')
    for key in ['seed','workers','gens']:p.add_argument(key,type=int)
    p.add_argument('--brake',action='store_true')
    search(**vars(p.parse_args()))
