"""Learn a landing transition by varying phase weights after the protected takeoff."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from shoot import FILE, SCALE3, init, worker
from core.memory.missions import write_json


def make(w, p):
    start, h1,k1,a1, t1, h2,k2,a2,t2, t3, ratio,bias,t4 = p
    start=int(round(start))
    idx=np.arange(start,100)
    times=np.array([start-1,start+t1,start+t1+t2, start+t1+t2+t3, min(98,start+t1+t2+t3+t4),99])
    if times[-3]>=times[-2]:
        times[-3]=times[-2]-.1
    middle=max(0.,k2*.45)
    goals=np.array([w[start-1], [h1,k1,a1], [h2,k2,a2],
                    [-ratio*middle+bias,middle,-(1-ratio)*middle], [0.,0.,0.],[0.,0.,0.]])
    curve=w.copy()
    curve[start:]=np.stack([np.interp(idx,times,g) for g in goals.T],axis=1)
    return np.clip(curve,-SCALE3,SCALE3)


def score(r):
    if r['trip'] or r['drift']>.05:
        return min(1250,r['steps'])*.004 - 25*max(0.,r['drift']-.045) - .4*bool(r['trip']) -.8*r['corrective']
    return min(1250,r['steps'])*.004 + 1. + r['quiet']*.001 + min(r['peak']*1000,6)*.3-1.0*r['corrective']


def search(label,source,seed,workers,gens):
    path=FILE/label
    path.mkdir(exist_ok=True)
    latest=path/'checkpoint.json'
    rng=np.random.default_rng(seed)
    w=np.array(json.loads((FILE/source).read_text())['angles'])
    low=np.array([45,-.50,.32,-.49,1,-.49,.32,-.47,3,6,.36,-.07,8])
    high=np.array([52,-.12,.79,-.12,9,-.13,.79,-.15,16,22,.63,.07,17])
    centers=[np.array([47,-.30,.62,-.32,4,-.27,.61,-.29,9,15,.46,0,14]),
             np.array([48,-.35,.67,-.27,3,-.30,.60,-.24,7,15,.46,0,14])]
    hall=[]
    start=0
    if latest.exists():
        state=json.loads(latest.read_text())
        rng.bit_generator.state=state['rng']
        hall=state['hall']
        start=state['next']
    with ProcessPoolExecutor(workers,initializer=init,initargs=(w,40,71311)) as pool:
        for gen in range(start,gens):
            params=[]
            for i in range(36):
                if i<2 and not gen:
                    p=centers[i]
                elif i<4 or not hall:
                    p=rng.uniform(low,high)
                else:
                    p=np.array(hall[min(int(rng.exponential(3.)),len(hall)-1)]['p'])
                    p=np.clip(p+rng.normal(size=len(p))*(high-low)*rng.choice([.04,.1,.23,.39]),low,high)
                params.append(p)
            weights=[make(w,p) for p in params]
            for p,a,r in zip(params,weights,pool.map(worker,[(a,2250) for a in weights],chunksize=1)):
                r.pop('rows')
                item=dict(score=score(r),metrics=r,p=p.tolist(),generation=gen)
                hall.append(item)
                if (r['quiet']==1000 and r['flights']==1 and r['steps']==2250
                        and not r['trip'] and r['drift']<=.05 and not r['corrective']):
                    candidate=dict(item,angles=a.tolist())
                    if not (path/'full.json').exists() or r['peak']>json.loads((path/'full.json').read_text())['metrics']['peak']:
                        write_json(path/'full.json',candidate)
            hall=sorted(hall,key=lambda o:o['score'],reverse=True)[:20]
            best=hall[0]
            write_json(path/'best.json',dict(best,angles=make(w,best['p']).tolist()))
            write_json(latest,dict(hall=hall,next=gen+1,rng=rng.bit_generator.state))
            print(gen+1,[(k,best['metrics'][k]) for k in ('steps','peak','drift','quiet','corrective','trip')],flush=True)
            if (path/'full.json').exists():
                break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('source')
    for key in ['seed','workers','gens']:
        p.add_argument(key,type=int)
    search(**vars(p.parse_args()))
