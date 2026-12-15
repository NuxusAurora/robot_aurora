"""Fit a quiet handoff against the actual fixed stop and its subsequent dynamics."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shoot
from shoot import FILE,SCALE3
from core.memory.missions import write_json


def residuals(w):
    end=1430
    r=shoot.engine.run(w,end,True)
    rows=np.array(r.pop('rows'))
    last=rows[-1]
    f=[]
    for lower,upper in [(1200,1230),(1230,1250),(1250,1260),(1260,1278),(1278,1300),
                        (1300,1340),(1340,1390),(1390,end)]:
        chunk=rows[(rows[:,0]>=lower)&(rows[:,0]<upper)]
        if not len(chunk):chunk=last[None,:]
        lin,ang=chunk[:,23:25].max(axis=0)
        f.extend([max(0.,lin-.030)*5.,max(0.,ang-.092)*2.,max(0.,.757-chunk[:,2].min())*30.])
    for chunk in np.array_split(rows,6):
        f.append(max(0.,chunk[:,12].max()-.048)*90.)
    f.extend([r['final_vx']*3.,r['final_omega'],last[6]*3.,
              6.*(r['com_x']+.23*r['com_vx']-r['foot_x']), r['com_vx']*1.7,
              30.*max(0.,abs(r['final_x'])-.045), .10*np.sum(rows[:,22]==0),
              (4.+(end-r['steps'])*.02 if r['trip'] else 0.)])
    return np.array(f),r


def run(label,source,prefix,seed,workers,gens):
    path=FILE/label;path.mkdir(exist_ok=True)
    w0=np.array(json.loads((FILE/source).read_text())['angles'])
    w=w0.copy()
    rng=np.random.default_rng(seed)
    grid=np.arange(prefix,100);start=0
    latest=path/'current.json'
    if latest.exists():
        cp=json.loads(latest.read_text());w=np.array(cp['angles']);rng.bit_generator.state=cp['rng'];start=cp['next']
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(w0,prefix,71311)) as pool:
        f,r=pool.submit(residuals,w).result()
        loss=f@f
        for gen in range(start,gens):
            dirs=[]
            width=rng.uniform(2.,7.)
            centers=np.linspace(prefix+rng.uniform(0,2),99,7)
            for c in centers:
                b=np.exp(-.5*((grid-c)/width)**2)
                for axis in range(3):
                    d=np.zeros_like(w);d[prefix:,axis]=b
                    dirs.append(d)
            D=np.array(dirs);eps=rng.uniform(.00012,.0006)
            weights=[*np.clip(w+eps*D,-SCALE3,SCALE3),*np.clip(w-eps*D,-SCALE3,SCALE3)]
            results=list(pool.map(residuals,weights,chunksize=1))
            J=np.array([(a[0]-b[0])/(2*eps) for a,b in zip(results[:len(D)],results[len(D):])]).T
            reg=rng.choice([.4,1.4,4.5,12.])
            dw=np.linalg.lstsq(np.vstack([J,np.eye(len(D))*reg]),np.r_[-f,np.zeros(len(D))],rcond=None)[0]
            delta=np.tensordot(dw,D,axes=1)
            delta*=min(1.,.07/(np.max(np.abs(delta))+1e-12))
            proposals=[np.clip(w+a*delta,-SCALE3,SCALE3) for a in [1.,.75,.5,.28,.13,.05,1.5]]
            out=list(pool.map(residuals,proposals))+results
            best=min(range(len(out)),key=lambda i:out[i][0]@out[i][0])
            ff,rr=out[best]
            if ff@ff<loss:
                w=(proposals+weights)[best];f,r=ff,rr;loss=f@f
            s=dict(angles=w.tolist(),loss=float(loss),metrics=r,next=gen+1,rng=rng.bit_generator.state)
            write_json(latest,s)
            if gen%2==0:
                print(gen,round(loss,5),r['steps'],r['quiet'],round(r['drift'],4),flush=True)
            if r['steps']==1430 and r['quiet']==180 and r['drift']<=.05:
                full=shoot.Runner(w,0,71311).run(w,2250); full.pop('rows')
                if full['quiet']==1000 and full['steps']==2250 and full['flights']==1 and full['peak']>=.005 and not full['corrective'] and full['drift']<=.05 and not full['trip']:
                    write_json(path/'full.json',dict(s,metrics=full));break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('source')
    for key in ['prefix','seed','workers','gens']:p.add_argument(key,type=int)
    run(**vars(p.parse_args()))
