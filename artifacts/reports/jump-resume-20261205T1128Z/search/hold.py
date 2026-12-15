"""Search terminal phase weights for a quiet transition to the fixed stop."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from shoot import FILE,SCALE3,Runner,init,worker
from core.memory.missions import write_json


def run(label,source,seed,workers):
    path=FILE/label;path.mkdir(exist_ok=True)
    w=np.array(json.loads((FILE/source).read_text())['angles'])
    trace=Runner(w,0,71311).run(w,1380,True)['rows']
    rows=np.array(trace)
    settled=rows[-1,17:20]
    rng=np.random.default_rng(seed)
    grid=np.arange(100)
    state=path/'checkpoint.json'
    hall=[]
    start=0
    if state.exists():
        old=json.loads(state.read_text());hall=old['hall'];start=old['next'];rng.bit_generator.state=old['rng']
    with ProcessPoolExecutor(workers,initializer=init,initargs=(w,75,71311)) as pool:
        for gen in range(start,45):
            params=[];models=[]
            for i in range(36):
                if not hall or i<7:
                    p=np.r_[rng.uniform(76,92),rng.uniform(2,14),rng.normal(0,.028,3)]
                else:
                    p=np.array(hall[min(int(rng.exponential(2)),len(hall)-1)]['p'])
                    p+=rng.normal(size=5)*np.r_[1.8,1.8,.008,.008,.008]*rng.choice([.4,.8,2.])
                p[:2]=np.clip(p[:2],[76,1],[97,16])
                alpha=np.clip((grid-p[0])/p[1],0,1)[:,None]
                a=w*(1-alpha)+(settled+p[2:])*alpha
                a=np.clip(a,-SCALE3,SCALE3)
                params.append(p);models.append(a)
            for p,a,res in zip(params,models,pool.map(worker,[(a,1370) for a in models],chunksize=1)):
                res.pop('rows')
                # 120 quiet ticks here means the prefix of the final two-second hold is quiet.
                if res['steps']==1370 and res['quiet']==120 and res['drift']<=.05:
                    full=Runner(a,0,71311).run(a,2250)
                    full.pop('rows')
                    if full['steps']==2250 and full['quiet']==1000 and not full['corrective'] and full['flights']==1 and full['drift']<=.05 and not full['trip']:
                        write_json(path/'full.json',dict(angles=a.tolist(),metrics=full,generation=gen,p=p.tolist()))
                        print('full',full,flush=True)
                        return
                score=res['quiet']-300*max(0,res['drift']-.045)-25*bool(res['trip'])
                hall.append(dict(p=p.tolist(),score=score))
            hall=sorted(hall,key=lambda e:e['score'],reverse=True)[:14]
            write_json(state,dict(hall=hall,next=gen+1,rng=rng.bit_generator.state))
            if gen%3==0:print(gen,hall[0]['score'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('source')
    p.add_argument('seed',type=int);p.add_argument('workers',type=int)
    run(**vars(p.parse_args()))
