"""Perturb safeguarded trials and project height-increasing neural weight updates into measured margins."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from core.evaluator.jump import verdict
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.training.jump_height import candidate_rank
from simulation.jump import JumpActor, trial

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'retimed/actor.npy'
PARENT_SHA='d49d347f837fc4f1757c8cd201f92911abc806af4d2a467a889fbaf7fe37de4e'
TRAIN=926014
DEV=(802121,802127,802138)
TARGET=.25
# Slightly inside the physical gates, to retain a margin at different initial pitches.
LIMIT=np.array([49.2,198.8,47.,14.3])
GENS=36


def metrics(r):
    return np.array([1000*r['clearance_m'],1000*r['drift_m'],100*r['peak_verified_joint_speed_rad_s'],
                     1000*r['stop_max_linear_m_s'],100*r['stop_max_angular_rad_s']])


def score(r):
    if r['steps']!=2250 or r['safety_trip'] or r['corrective_step'] or r['flights']!=1:
        return -10000.+r['steps']
    v=metrics(r)
    return v[0]-np.maximum(v[1:]-LIMIT,0.)@np.array([.38,.06,.045,.075])-.06*(1000-r['quiet_ticks'])


def evaluate(pair):
    w,s=pair
    return trial(JumpActor.from_weights(w),s)


def run():
    path=HERE/'constrained'; path.mkdir(exist_ok=True);rng=np.random.default_rng(43750)
    cp=path/'checkpoint.json'; grid=np.arange(100)
    if cp.exists():
        d=json.loads(cp.read_bytes());w=np.array(d['weights']);r=d['measurement'];start=d['generation'];rng.bit_generator.state=d['rng'];count=d['count']
    else:
        w=JumpActor.load(SOURCE,PARENT_SHA).weights; r=evaluate((w,TRAIN));start=0;count=1
    with ProcessPoolExecutor(8) as pool:
        for gen in range(start,GENS):
            cs=[rng.uniform(27,40),rng.uniform(39,46),rng.uniform(45,52),rng.uniform(51,70),rng.uniform(75,98)]
            directions=[]
            for c in cs:
                width=rng.uniform(1.,6.)
                pulse=np.exp(-.5*((grid-c)/width)**2)
                for joint in range(3):
                    direction=np.zeros_like(w); direction[joint,:100]=pulse;directions.append(direction)
            dirs=np.array(directions);eps=float(rng.choice([.0002,.0004,.0007,.0012]));base=metrics(r)
            probes=[*list(w+eps*dirs),*list(w-eps*dirs)]
            rr=list(pool.map(evaluate,[(v,TRAIN) for v in probes]));jac=[];n=len(dirs)
            for a,b in zip(rr[:n],rr[n:]):
                va=metrics(a) if a['steps']==2250 and not a['safety_trip'] else None
                vb=metrics(b) if b['steps']==2250 and not b['safety_trip'] else None
                jac.append(((va-vb)/(2*eps) if va is not None and vb is not None else
                            (va-base)/eps if va is not None else (base-vb)/eps if vb is not None else np.zeros(5)))
            J=np.array(jac).T; lines=[]
            for trust in [.003,.012,.045,.13]:
                # Include slack so a locally unsatisfiable margin still yields an improvement direction.
                fit=linprog(np.r_[-J[0],[1.,.4,.1,.4]],A_ub=np.c_[J[1:],-np.eye(4)],b_ub=LIMIT-base[1:],
                    bounds=[(-trust,trust)]*n+[(0,None)]*4,method='highs')
                if fit.success:
                    shift=np.tensordot(fit.x[:n],dirs,axes=1)
                    lines.extend([w+t*shift for t in (.25,.65,1.)])
            lr=list(pool.map(evaluate,[(v,TRAIN) for v in lines]));all_rows=rr+lr; all_w=probes+lines
            ix=max(range(len(all_rows)),key=lambda i:score(all_rows[i])); improved=score(all_rows[ix])>score(r)
            if improved:w,r=all_w[ix],all_rows[ix]
            count+=len(all_rows)
            write_json(path/f'generation-{gen+1:03d}.json',dict(trials=all_rows,selected_weights=w.tolist(),selected=r))
            write_json(cp,dict(generation=gen+1,count=count,weights=w.tolist(),measurement=r,rng=rng.bit_generator.state))
            print(gen+1, r['clearance_m'], r['drift_m'], r['peak_verified_joint_speed_rad_s'],flush=True)
        candidates=[JumpActor.load(SOURCE,PARENT_SHA).weights]; seen={candidates[0].tobytes()}
        for fp in sorted(path.glob('generation-*.json')):
            d=json.loads(fp.read_bytes());q=np.array(d['selected_weights'])
            if not verdict(d['selected']) and q.tobytes() not in seen:
                candidates.append(q);seen.add(q.tobytes())
        rr=list(pool.map(evaluate,[(q,s) for q in candidates for s in (TRAIN,*DEV)]));groups=[rr[i:i+4] for i in range(0,len(rr),4)]
        ix=max(range(len(groups)),key=lambda i:min(candidate_rank(v,TARGET) for v in groups[i]));actor=path/'actor.npy'
        np.save(actor,candidates[ix],allow_pickle=False)
        write_json(path/'training.json',dict(sha256=sha256(actor),parent_sha256=PARENT_SHA,min_clearance_m=TARGET,
            seed=TRAIN,development_seeds=[TRAIN,*DEV],search_trials=count,development_trials_count=len(rr),
            development_trials=groups,selected=ix,selected_rows=groups[ix],generations=GENS))

if __name__=='__main__':run()
