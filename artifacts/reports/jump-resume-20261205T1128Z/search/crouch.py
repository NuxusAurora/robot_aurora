"""Recover to a balanced partial squat before the existing fixed-stop handoff."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shoot
from shoot import FILE,SCALE3
from core.memory.missions import write_json


def curve(w,p):
    start=int(round(p[0]))
    t0,t1,t2=p[1:4]
    grid=np.arange(start,100)
    k=p[10];final=np.array([-.49*k+p[11],k,-.51*k+p[12]])
    times=[start-1,start+t0,start+t0+t1,start+t0+t1+t2]
    poses=np.array([w[start-1],p[4:7],p[7:10],final])
    a=w.copy()
    a[start:]=np.stack([np.interp(grid,times,col) for col in poses.T],axis=1)
    return np.clip(a,-SCALE3,SCALE3)


def probe(task):
    w,end=task
    r=shoot.engine.run(w,end,True)
    rows=np.array(r.pop('rows'))
    r['unsupported']=int(np.sum(rows[:,22]==0))
    r['last_z']=float(rows[-1,2])
    return r


def cost(r,end):
    cp=r['com_x']+.23*r['com_vx']-r['foot_x']
    return (70*np.log1p(max(0,r['drift']-.044)) + 13*max(0.,abs(cp)-.014)
            + 1.5*abs(r['final_vx'])+1.3*abs(r['com_vx'])+.48*abs(r['final_omega'])
            + 3*max(0.,abs(r['final_pitch'])-.09)+20*max(0.,.762-r['last_z'])
            + .35*min(14,r['unsupported']) +
            (8+max(0,end-r['steps'])*.04 if r['trip'] else 0))


def run(label,source,seed,gens,workers):
    path=FILE/label;path.mkdir(exist_ok=True)
    w=np.array(json.loads((FILE/source).read_text())['angles'])
    rng=np.random.default_rng(seed)
    low=np.array([53,1,2,5,-.50,.42,-.5,-.48,.30,-.45,.23,-.11,-.11])
    high=np.array([61,10,16,20,-.18,.79,-.17,-.12,.74,-.10,.60,.11,.11])
    base=np.array([56,5,7,12,-.36,.65,-.30,-.27,.57,-.26,.43,.00,.00])
    latest=path/'checkpoint.json';hall=[];start=0
    if latest.exists():
        cp=json.loads(latest.read_text());hall=cp['hall'];start=cp['next'];rng.bit_generator.state=cp['rng']
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(w,52,71311)) as pool:
        for gen in range(start,gens):
            params=[];models=[]
            for i in range(48):
                if not hall or i<5:
                    p=base.copy()
                    if i:p+=rng.normal(size=len(p))*(high-low)*rng.choice([.14,.3,.55])
                else:
                    p=np.array(hall[min(int(rng.exponential(4)),len(hall)-1)]['p'])
                    p+=rng.normal(size=len(p))*(high-low)*rng.choice([.025,.065,.17,.29,.45])
                p=np.clip(p,low,high);params.append(p);models.append(curve(w,p))
            end=1110
            for p,a,r in zip(params,models,pool.map(probe,[(w,end) for w in models],chunksize=1)):
                hall.append(dict(cost=cost(r,end),p=p.tolist(),metrics=r,generation=gen))
            uniq={}
            for item in sorted(hall,key=lambda o:o['cost']):
                uniq.setdefault(round(item['cost'],6),item)
                if len(uniq)>=18:break
            hall=list(uniq.values());top=hall[0];a=curve(w,np.array(top['p']))
            write_json(path/'best.json',dict(top,angles=a.tolist()))
            write_json(latest,dict(hall=hall,next=gen+1,rng=rng.bit_generator.state))
            if gen%3==0:
                rr=top['metrics'];print(gen,round(top['cost'],3),rr['steps'],round(rr['drift'],4),rr['unsupported'],flush=True)
            if top['cost']<1. and gen%2==0:
                r=shoot.Runner(a,0,71311).run(a,2250);r.pop('rows')
                write_json(path/'check-full.json',dict(metrics=r,angles=a.tolist(),generation=gen))
                if (r['steps']==2250 and r['flights']==1 and r['flight']>=10 and r['peak']>.005
                        and not r['trip'] and not r['corrective'] and r['drift']<=.05 and r['quiet']==1000):
                    write_json(path/'full.json',dict(top,metrics=r,angles=a.tolist()));break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('source')
    for key in ['seed','gens','workers']:p.add_argument(key,type=int)
    run(**vars(p.parse_args()))
