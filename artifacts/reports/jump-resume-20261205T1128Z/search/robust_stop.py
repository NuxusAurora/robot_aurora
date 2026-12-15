"""Fit the stop transition across training pitches; confirm full independent rollouts."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from shoot import FILE,SCALE3,Runner
from core.memory.missions import write_json

SEEDS=(91000,91015,91121)
CHECK=(71311,91000,91011,91005,91015,91111,91090,91065,91121)
engines={}


def initialize(w,prefix):
    global engines
    engines={seed:Runner(w,prefix,seed) for seed in SEEDS}


def evaluate(task):
    w,seed=task
    r=engines[seed].run(w,1390,True)
    a=np.array(r.pop('rows'))
    segments=[]
    for k,l in [(1250,1257),(1257,1264),(1264,1271),(1271,1280),(1280,1300),(1300,1340),(1340,1390)]:
        group=a[(a[:,0]>=k)&(a[:,0]<l)]
        if not len(group):
            segments += [10.,10.]
        else:
            segments += [group[:,23].max()/.05,group[:,24].max()/.15]
    segments.extend([max(0.,r['drift']-.048)*400.,abs(r['final_vx'])/.045,
                     max(0.,.753-a[-1,2])*100., min(10.,(a[:,22]==0).sum()),
                     10. if r['trip'] else 0.])
    return np.array(segments)


def batch(pool,models):
    results=list(pool.map(evaluate,[(w,s) for w in models for s in SEEDS],chunksize=1))
    return [np.concatenate(results[i:i+len(SEEDS)]) for i in range(0,len(results),len(SEEDS))]


def objective(v):
    excess=np.maximum(0.,v-.72)
    return float(excess.max()+.34*np.sqrt(excess@excess))


def complete(w,seed):
    rr=Runner(w,0,seed).run(w,2250)
    rr.pop('rows'); return rr


def ok(r):
    return (r['steps']==2250 and not r['trip'] and not r['corrective'] and r['peak']>=.005
            and r['flights']==1 and r['flight']>=10 and r['quiet']==1000 and r['drift']<=.05)


def run(label,source,seed,workers,gens):
    path=FILE/label;path.mkdir(exist_ok=True)
    w0=np.array(json.loads((FILE/source).read_text())['angles']);w=w0.copy()
    prefix=85;grid=np.arange(prefix,100)
    start=0;rng=np.random.default_rng(seed);latest=path/'checkpoint.json'
    if latest.exists():
        o=json.loads(latest.read_text());w=np.array(o['angles']);rng.bit_generator.state=o['rng'];start=o['next']
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=(w0,prefix)) as pool:
        f=batch(pool,[w])[0];loss=objective(f)
        for gen in range(start,gens):
            centers=np.linspace(prefix+rng.uniform(0,2),100,5)
            width=rng.uniform(1.,5.)
            ds=[]
            for c in centers:
                b=np.exp(-.5*((grid-c)/width)**2)
                for j in range(3):
                    d=np.zeros_like(w);d[prefix:,j]=b;ds.append(d)
            ds=np.array(ds);eps=rng.uniform(.00013,.00065)
            pert=[*np.clip(w+eps*ds,-SCALE3,SCALE3),*np.clip(w-eps*ds,-SCALE3,SCALE3)]
            out=batch(pool,pert)
            J=np.array([(a-b)/(2*eps) for a,b in zip(out[:len(ds)],out[len(ds):])]).T
            excess=np.maximum(0.,f-.65)
            importance=np.where(f>.6,np.power(np.maximum(f-.52,.04),.8),.02)
            mat=J*importance[:,None]
            ridge=rng.choice([1.2,4.,10.])
            x=np.linalg.lstsq(np.vstack([mat,ridge*np.eye(len(ds))]),np.r_[-excess*importance,np.zeros(len(ds))],rcond=None)[0]
            shift=np.tensordot(x,ds,axes=1)
            shift*=min(1.,.045/(np.max(np.abs(shift))+1e-12))
            probes=[np.clip(w+a*shift,-SCALE3,SCALE3) for a in [1.,.72,.48,.25,.12,.05,1.4]]
            for _ in range(6):
                perturb=np.tensordot(rng.normal(0,rng.choice([.001,.004,.012]),len(ds)),ds,axes=1)
                probes.append(np.clip(w+perturb,-SCALE3,SCALE3))
            all_res=batch(pool,probes)+out
            best=min(range(len(all_res)),key=lambda i:objective(all_res[i]))
            new=objective(all_res[best])
            if new<loss:
                w=(probes+pert)[best];f=all_res[best];loss=new
            state=dict(angles=w.tolist(),next=gen+1,loss=loss,maximum=float(max(f)),rng=rng.bit_generator.state)
            write_json(latest,state)
            print(gen,round(loss,4),[round(max(v[:14]),3) for v in np.split(f,len(SEEDS))],flush=True)
            if np.max(f)<.95:
                with ProcessPoolExecutor(min(6,workers)) as checks:
                    rr=list(checks.map(complete,[w]*len(CHECK),CHECK))
                write_json(path/'validation.json',dict(rows=rr,iteration=gen))
                if all(ok(r) for r in rr):
                    write_json(path/'full.json',dict(state,metrics=rr[0],training_checks=rr));break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('source')
    for key in ['seed','workers','gens']:p.add_argument(key,type=int)
    run(**vars(p.parse_args()))
