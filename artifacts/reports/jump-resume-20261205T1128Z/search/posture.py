"""Explore crouch depth and independent joint timing around a saved jump trajectory."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shoot import FILE,SCALE3,init,worker,Runner
from core.memory.missions import write_json

low=np.array([0., .15,-.10,-.10, -.07,-.07,-.08, -4,-4,-4, -.12,-.12,-.12, -.13,-.13,-.13,-.10,-.10,-.10])
high=np.array([9., .85,.11,.11, .09,.09,.09, 4,4,4, .12,.12,.12, .13,.13,.13,.1,.1,.1])

def curve(anchor,p):
    delay,hip_share,lean,ank_bias=p[:4]
    grid=np.arange(100)
    # Extend the preparatory crouch, then change the timing of each joint's
    # unloading and braking phase. Units are 20-ms decisions and radians.
    shoulder=np.clip((grid-24.)/9.,0.,1.)
    clock=grid-delay*shoulder
    u=clock-44.
    each=clock[:,None]+np.exp(-.5*(u/4.)**2)[:,None]*p[7:10]
    w=np.stack([np.interp(each[:,j],grid,anchor[:,j]) for j in range(3)],axis=1)
    wave=shoulder*np.clip((72.-clock)/15.,0.,1.)
    deeper=delay*.02
    w+=wave[:,None]*np.array([-deeper*hip_share+lean,deeper,-deeper*(1-hip_share)+ank_bias])
    for c,s,d in [(37,3,p[4:7]),(42,2.3,p[10:13]),(46,2.1,p[13:16]),(49,3,p[16:19])]:
        w+=np.exp(-.5*((clock-c)/s)**2)[:,None]*d
    w[:24]=anchor[:24]
    return np.clip(w,-SCALE3,SCALE3)


def scores(r,end):
    h=min(6.3,max(-.2,1000*r['raw']))
    ok=r['steps']==end and not r['trip']
    post=min(1.,r['post']/44.)
    bad=max(0.,r['drift']-.042)*85. + .5*r['corrective']
    v=abs(r['launch_vx'])+.6*abs(r['land_vz'])+.4*abs(r['launch_pitch'])
    s=1.5*post+2.*ok-.2*min(1.,max(0,r['end_speed']-2.))
    return [h+.22*s-bad, min(h,5.7)*.75+s*1.1-bad-.6*v,
            min(h,5.4)*.70+s*1.6-bad-.5*v,
            min(h,3.6)*.65+s*1.8-bad-1.5*v,
            h*.75+s*.6-bad-2.*v]


def optimize(label,source,seed,gens,workers):
    w=np.array(json.loads((FILE/source).read_text())['angles'])
    path=FILE/label
    path.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    halls=[[] for i in range(5)]
    latest=path/'checkpoint.json';start=0
    if latest.exists():
        s=json.loads(latest.read_text()); rng.bit_generator.state=s['rng']; halls=s['halls']; start=s['next']
    with ProcessPoolExecutor(workers,initializer=init,initargs=(w,24,71311)) as pool:
        for gen in range(start,gens):
            params=[];angles=[]; ends=[]
            for i in range(42):
                m=i%5
                if not gen or i<4:
                    p=np.zeros(19);p[:2]=[rng.uniform(0,8),rng.uniform(.3,.7)]
                    p[2:]=rng.normal(0,.10,len(p)-2)*(high-low)[2:]
                else:
                    bank=halls[m if rng.random()<.85 else rng.integers(5)]
                    p=np.array(bank[min(int(rng.exponential(2.8)),len(bank)-1)]['p'])
                    p+=rng.normal(size=len(p))*(high-low)*rng.choice([.015,.035,.075,.14,.24],p=[.15,.25,.28,.22,.10])
                p=np.clip(p,low,high)
                a=curve(w,p);end=772+round(p[0]*10)
                params.append(p);angles.append(a);ends.append(end)
            for p,a,end,r in zip(params,angles,ends,pool.map(worker,zip(angles,ends),chunksize=1)):
                r.pop('rows')
                item=dict(p=p.tolist(),metrics=r,generation=gen,end=end)
                for j,s in enumerate(scores(r,end)):
                    halls[j].append(dict(item,score=s))
                if r['steps']==end and r['peak']>.0052 and not r['trip'] and not r['corrective'] and r['drift']<.047:
                    write_json(path/'prefix-pass.json',dict(item,angles=a.tolist()))
            for j,bank in enumerate(halls):
                uniq={}
                for item in sorted(bank,key=lambda e:e['score'],reverse=True):
                    rr=item['metrics'];uniq.setdefault((round(item['score'],5),rr['steps'],round(rr['peak'],5)),item)
                    if len(uniq)>=14:break
                halls[j]=list(uniq.values())
                top=halls[j][0];write_json(path/f'best-{j}.json',dict(top,angles=curve(w,np.array(top['p'])).tolist()))
            write_json(latest,dict(rng=rng.bit_generator.state,next=gen+1,halls=halls))
            if gen%5==0:
                print(gen,[(round(b[0]['metrics']['peak']*1000,2),b[0]['metrics']['post'],b[0]['metrics']['steps']==b[0]['end']) for b in halls],flush=True)
            if (path/'prefix-pass.json').exists():break

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('source')
    for key in ['seed','gens','workers']:p.add_argument(key,type=int)
    optimize(**vars(p.parse_args()))
