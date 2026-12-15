"""Fit recovery phase weights to quiet double support, checking each physical tick."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shoot
from shoot import FILE,SCALE3
from core.memory.missions import write_json


def feedback(task):
    w,end=task
    r=shoot.engine.run(w,end,True)
    rows=np.array(r.pop('rows'))
    begin=250+shoot.engine.prefix*10
    # Relative to where the feet have landed, the pelvis should return over
    # the same place on the sole footprint as in the initial quiet stance.
    e=shoot.engine.env
    dx=e.data.geom_xpos[shoot.engine.feet,0].mean()-shoot.engine.foot_origin[:,0].mean()
    samples=[]
    for tick in (end-55,end-15,end-1):
        i=min(max(0,tick-begin),len(rows)-1)
        v=rows[i]
        samples += [(v[1]-dx)*8.,v[4]*2.,v[6]*1.5,v[3]*6.,v[21]*.8]
    for part in np.array_split(rows,8):
        samples.append(max(0.,np.max(part[:,12])-.041)*70.)
    samples += [float((rows[:,22]==0).sum())*.025,
                2+max(0,end-r['steps'])*.015 if r['trip'] else 0.]
    return np.array(samples), r


def optimize(label,source,prefix,seed,iterations,workers,end):
    path=FILE/label
    path.mkdir(exist_ok=True)
    w0=np.array(json.loads((FILE/source).read_text())['angles'])
    w=w0.copy()
    grid=np.arange(prefix,100)
    rng=np.random.default_rng(seed)
    start=0
    latest=path/'current.json'
    if latest.exists():
        s=json.loads(latest.read_text()); w=np.array(s['angles'])
        start=s['iteration']+1; rng.bit_generator.state=s['rng']
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(w0,prefix,71311)) as pool:
        f,r=pool.submit(feedback,(w,end)).result()
        cost=float(f@f)
        for it in range(start,iterations):
            centers=np.linspace(prefix+rng.uniform(0,3),99,8)
            width=rng.uniform(2.6,8)
            dirs=[]
            for c in centers:
                b=np.exp(-.5*((grid-c)/width)**2)
                for axis in range(3):
                    d=np.zeros_like(w); d[prefix:,axis]=b
                    dirs.append(d)
            D=np.array(dirs)
            eps=rng.uniform(.0002,.0006)
            weights=[*np.clip(w+eps*D,-SCALE3,SCALE3),*np.clip(w-eps*D,-SCALE3,SCALE3)]
            out=list(pool.map(feedback,[(p,end) for p in weights],chunksize=1))
            J=np.array([(a[0]-b[0])/(2*eps) for a,b in zip(out[:len(D)],out[len(D):])]).T
            ridge=rng.choice([.2,1.,4.,12.])
            delta=np.linalg.lstsq(np.vstack((J,np.eye(len(D))*ridge)),np.r_[-f,np.zeros(len(D))],rcond=None)[0]
            offset=np.tensordot(delta,D,axes=1)
            offset*=min(1.,.06/(np.max(np.abs(offset))+1e-12))
            options=[np.clip(w+a*offset,-SCALE3,SCALE3) for a in [1.,.7,.45,.25,.10,.04,1.5]]
            out2=list(pool.map(feedback,[(p,end) for p in options],chunksize=1))
            all_out=out2+out
            idx=min(range(len(all_out)),key=lambda i:np.dot(all_out[i][0],all_out[i][0]))
            ff,rr=all_out[idx]; value=float(ff@ff)
            if value<cost:
                w=(options+weights)[idx]; cost=value; f=ff; r=rr
            state=dict(angles=w.tolist(),metrics=r,cost=cost,iteration=it,rng=rng.bit_generator.state)
            write_json(latest,state)
            if it%2==0:
                print(it, round(cost,5), r['steps'],round(r['drift'],4),np.round(f[:5],3).tolist(),flush=True)
            if cost<.04 or it%5==4:
                full=shoot.Runner(w,0,71311).run(w,2250)
                full.pop('rows')
                if (full['steps']==2250 and full['quiet']==1000 and not full['trip'] and
                    full['flights']==1 and not full['corrective'] and full['drift']<=.05):
                    write_json(path/'full.json',dict(state,metrics=full))
                    break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('source')
    for key in ['prefix','seed','iterations','workers','end']:p.add_argument(key,type=int)
    optimize(**vars(p.parse_args()))
