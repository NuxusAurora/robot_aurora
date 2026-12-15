"""Evolve a braking transition from a verified soft landing and prior full recovery."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shoot
from shoot import FILE,SCALE3
from core.memory.missions import write_json


def probed(task):
    w,end=task
    r=shoot.engine.run(w,end,True)
    rows=np.array(r.pop('rows'))
    # Keep positions and velocities around the braking interval so the search
    # can distinguish an early forward fall from a recoverable landing.
    r['loss_of_support']=int(np.sum(rows[rows[:,0]>780,22]==0))
    return r


def mix(h,l,p):
    start,span,shift,rate=p[:4]
    grid=np.arange(100)
    ix=47.+(grid-51.5)*rate+shift
    later=np.stack([np.interp(ix,grid,col) for col in l.T],axis=1)
    for i,(center,width) in enumerate([(54,3.8),(60,6.),(71,8.),(86,9.)]):
        later+=np.exp(-.5*((grid-center)/width)**2)[:,None]*p[4+i*3:7+i*3]
    alpha=np.clip((grid-start)/span,0.,1.)[:,None]
    return np.clip(h*(1-alpha)+later*alpha,-SCALE3,SCALE3)


def cost(r,end):
    return (90*max(0.,r['drift']-.042) + 2*abs(r['final_vx'])+.7*abs(r['final_pitch'])+
            .25*abs(r['final_omega'])+.13*min(8,r['loss_of_support']) + .75*r['corrective']+
            (2.5+(end-r['steps'])*.018 if r['trip'] else 0.))


def run(label,high,low,seed,gens,workers,end):
    path=FILE/label;path.mkdir(exist_ok=True)
    h=np.array(json.loads((FILE/high).read_text())['angles'])
    l=np.array(json.loads((FILE/low).read_text())['angles'])
    rng=np.random.default_rng(seed)
    base=np.r_[51.,5.,0,1.12,np.zeros(12)]
    scale=np.r_[2.,4.,2.,.15,np.array([.1,.13,.12]*4)]
    hall=[];start=0
    latest=path/'checkpoint.json'
    if latest.exists():
        old=json.loads(latest.read_text());hall=old['hall'];start=old['next'];rng.bit_generator.state=old['rng']
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(h,48,71311)) as pool:
        for gen in range(start,gens):
            models=[];params=[]
            for i in range(40):
                if not hall or i<3:
                    p=base.copy();sigma=.8 if i else 0.
                else:
                    p=np.array(hall[min(int(rng.exponential(4)),len(hall)-1)]['p'])
                    sigma=rng.choice([.045,.12,.25,.5,.9])
                p+=rng.normal(size=len(p))*scale*sigma
                p[:4]=np.clip(p[:4],[48,1,-5,.66],[56,14,5,1.6]);p[4:]=np.clip(p[4:],-.32,.32)
                models.append(mix(h,l,p));params.append(p)
            for p,w,r in zip(params,models,pool.map(probed,[(w,end) for w in models],chunksize=1)):
                item=dict(p=p.tolist(),cost=cost(r,end),metrics=r,generation=gen)
                hall.append(item)
            uniq={}
            for item in sorted(hall,key=lambda o:o['cost']):
                uniq.setdefault(round(item['cost'],6),item)
                if len(uniq)>=20:break
            hall=list(uniq.values());top=hall[0]
            w=mix(h,l,np.array(top['p']))
            write_json(path/'best.json',dict(top,angles=w.tolist()))
            write_json(latest,dict(hall=hall,next=gen+1,rng=rng.bit_generator.state))
            if gen%3==0:
                r=top['metrics']; print(gen,round(top['cost'],4),r['steps'],round(r['drift'],4),
                                        round(r['final_vx'],3),r['corrective'],r['trip'],flush=True)
            if top['cost']<.48 and gen%3==0:
                r=shoot.Runner(w,0,71311).run(w,2250)
                r.pop('rows')
                write_json(path/'check-full.json',r)
                if r['quiet']==1000 and r['steps']==2250 and r['flights']==1 and r['peak']>=.005 and not r['trip'] and not r['corrective'] and r['drift']<=.05:
                    write_json(path/'full.json',dict(top,angles=w.tolist(),metrics=r));break

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['label','high','low']:p.add_argument(key)
    for key in ['seed','gens','workers','end']:p.add_argument(key,type=int)
    run(**vars(p.parse_args()))
