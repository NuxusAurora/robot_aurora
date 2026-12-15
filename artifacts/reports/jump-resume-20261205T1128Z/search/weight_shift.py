"""Optimize the approach posture and post-impact capture point on the standard floor."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shoot
from shoot import FILE,SCALE3
from core.memory.missions import write_json


def make(w,p):
    grid=np.arange(100)
    curve=w.copy()
    s=np.clip((grid-3)/max(5,p[0]),0,1)
    s=s*s*(3-2*s)
    t=np.clip((grid-p[1])/7.,0,1);t=t*t*(3-2*t)
    curve+=s[:,None]*((1-t[:,None])*p[2:5]+t[:,None]*p[5:8])
    for j,(c,wid) in enumerate([(43,4.5),(49,2.),(54,3.),(60,5.)]):
        curve+=np.exp(-.5*((grid-c)/wid)**2)[:,None]*p[8+3*j:11+3*j]
    curve[:3]=w[:3]
    return np.clip(curve,-SCALE3,SCALE3)


def costs(r,end):
    h=max(0.,5.42-1000*r['peak'])
    drift=max(0.,r['drift']-.041)
    capture=r['com_x']+.25*r['com_vx']-r['foot_x']
    danger=max(0.,abs(capture)-.024)
    failure=(4+max(0,end-r['steps'])*.045 if r['trip'] or r['steps']<end else 0)
    motion=abs(r['final_vx'])*1.5+abs(r['final_omega'])*.13+abs(r['final_pitch'])*.8
    return [h*2.+drift*75+danger*50+motion+failure+1.9*r['corrective'],
            h*3.3+drift*60+danger*27+motion*.75+failure+1.2*r['corrective'],
            h*1.2+drift*70+danger*80+motion+failure+2.1*r['corrective']]


def run(label,source,seed,gens,workers):
    path=FILE/label;path.mkdir(exist_ok=True)
    w=np.array(json.loads((FILE/source).read_text())['angles'])
    end=856
    base=np.r_[20.,43.,np.zeros(18)]
    scale=np.r_[9,7, .034,.025,.038, .034,.025,.035, np.full(12,.028)]
    halls=[[] for j in range(3)];start=0
    rng=np.random.default_rng(seed)
    latest=path/'checkpoint.json'
    if latest.exists():
        o=json.loads(latest.read_text());halls=o['halls'];rng.bit_generator.state=o['rng'];start=o['next']
    with ProcessPoolExecutor(workers,initializer=shoot.init,initargs=(w,3,71311)) as pool:
        for gen in range(start,gens):
            models=[];params=[]
            for i in range(36):
                if gen==0 or i<3:
                    p=base.copy();sigma=.65 if i else 0.
                else:
                    bank=halls[i%3];p=np.array(bank[min(int(rng.exponential(2.5)),len(bank)-1)]['p'])
                    sigma=rng.choice([.055,.14,.3,.55,.95])
                p+=rng.normal(size=len(p))*scale*sigma
                p[:2]=np.clip(p[:2],[7,29],[38,57]);p[2:]=np.clip(p[2:],-.16,.16)
                params.append(p);models.append(make(w,p))
            for p,weights,r in zip(params,models,pool.map(shoot.worker,[(v,end) for v in models],chunksize=1)):
                r.pop('rows'); item=dict(p=p.tolist(),metrics=r,generation=gen)
                for j,score in enumerate(costs(r,end)):
                    halls[j].append(dict(item,cost=score))
                if (r['peak']>.00518 and r['steps']==end and not r['trip'] and not r['corrective'] and r['drift']<.047
                        and abs(r['com_x']+.25*r['com_vx']-r['foot_x'])<.036 and abs(r['final_vx'])<.19):
                    write_json(path/'prefix-pass.json',dict(item,angles=weights.tolist()))
            for j,bank in enumerate(halls):
                uniq={}
                for item in sorted(bank,key=lambda o:o['cost']):
                    uniq.setdefault(round(item['cost'],6),item)
                    if len(uniq)>=16:break
                halls[j]=list(uniq.values());top=halls[j][0]
                write_json(path/f'best-{j}.json',dict(top,angles=make(w,np.array(top['p'])).tolist()))
            write_json(latest,dict(halls=halls,next=gen+1,rng=rng.bit_generator.state))
            if gen%5==0:
                print(gen,[(round(h[0]['cost'],2),round(h[0]['metrics']['peak']*1000,2),h[0]['metrics']['steps']) for h in halls],flush=True)
            if (path/'prefix-pass.json').exists():break

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('source')
    for key in ['seed','gens','workers']:p.add_argument(key,type=int)
    run(**vars(p.parse_args()))
