"""Broader takeoff search. Retime each leg output, vary crouch depth, push-off and leg tuck."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.evaluator.jump import verdict
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.training.jump_height import candidate_rank
from simulation.jump import JumpActor, trial

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'search/actor.npy'
SOURCE_SHA = '9cbe915cba7611b9cf359f70a78c59ceca30e7d1e7a3274eefbede70dea2e246'
TRAINING_SEED = 926014
VALIDATION_SEEDS = (802121, 802127, 802138)
TARGET = .25
GENS, SIZE, ELITES = 28, 32, 5
GRID = np.arange(100)
SOURCE_KNOTS = np.array([0., 27., 39., 46., 52., 65., 85., 99.])
WIDTHS = np.array([11., 6., 3., 3., 5., 8.])
CENTERS = np.array([26., 38., 44., 49., 54., 66.])
BASIS = np.exp(-.5 * ((GRID[:, None] - CENTERS) / WIDTHS) ** 2)


def warp(original, p):
    # Params 0..3 shift the crouch, extension, retraction and recovery knots, separately per joint.
    out = original.copy()
    for k, v in enumerate(p.reshape(3, 10)):
        times = SOURCE_KNOTS.copy()
        times[2:6] += v[:4] * np.array([5., 4., 5., 8.])
        times = np.maximum.accumulate(times - .2 * np.arange(8)) + .2 * np.arange(8)
        timeline = np.interp(GRID, times, SOURCE_KNOTS)
        out[k, :100] = np.interp(timeline, GRID, original[k, :100]) + BASIS @ v[4:]
    return out


def evaluate(pair):
    w, seed = pair
    return trial(JumpActor.from_weights(w), seed)


def priority(row):
    # A continuous landing penalty gives near misses a gradient before the stable basin is found.
    deficit = (row['safety_trip'] * max(0, 1000-row['steps']) * .015 + 3.*row['safety_trip']
               + 3.*row['corrective_step'] + 200.*max(0, row['drift_m']-.048)
               + .004 * (1000-row['quiet_ticks']) + 4.*abs(row['flights']-1))
    return 1000 * row['clearance_m'] - deficit


def search():
    folder = HERE/'retimed'; folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(108426)
    origin = JumpActor.load(SOURCE, SOURCE_SHA).weights
    cp = folder/'checkpoint.json'
    if cp.exists():
        state = json.loads(cp.read_bytes()); rng.bit_generator.state = state['rng']
        pool_params = [np.array(v) for v in state['elite_params']]
        best = state['best']; row_best = best['row']; p_best = np.array(best['p']); start = state['generation']
        high = state['high']
    else:
        p_best = np.zeros(30); row_best = evaluate((origin, TRAINING_SEED)); start = 0
        pool_params = [p_best.copy() for _ in range(ELITES)]
        high = dict(p=p_best.tolist(), row=row_best)
    with ProcessPoolExecutor(8) as pool:
        for gen in range(start, GENS):
            ps = []
            for i in range(SIZE//2):
                center = p_best if i % 3 == 0 else pool_params[i % len(pool_params)]
                # The broad branch can retime several control periods and reverse the learned action.
                amp = [.006, .02, .08, .22, .55, 1.0][i%6] * (1. if gen<18 else .65)
                noise = rng.normal(0., amp, (3,10))
                if i%4 == 0:
                    noise[1:,:4] = noise[:1,:4]
                if i%4 == 1:
                    noise[:,:4] = 0.
                noise[:,4:] *= rng.choice([.2, .6, 1.])
                ps.extend([np.clip(center+noise.ravel(),-1.7,1.7), np.clip(center-noise.ravel(),-1.7,1.7)])
            rows = list(pool.map(evaluate, [(warp(origin, p),TRAINING_SEED) for p in ps]))
            eligible = [(priority(r),p,r) for p,r in zip(ps,rows)]
            for _, p, r in eligible:
                if candidate_rank(r,TARGET)>candidate_rank(row_best,TARGET):
                    p_best, row_best = p, r
                if r['clearance_m']>high['row']['clearance_m']:
                    high = dict(p=p.tolist(),row=r)
            pool_params = [x[1] for x in sorted(eligible,key=lambda x:x[0],reverse=True)[:ELITES-1]] + [np.array(high['p'])]
            write_json(folder/f'generation-{gen+1:03d}.json', dict(trials=rows, parameters=[p.tolist() for p in ps]))
            write_json(cp,dict(generation=gen+1,rng=rng.bit_generator.state,elite_params=[p.tolist() for p in pool_params],
                               high=high, best=dict(p=p_best.tolist(),row=row_best)))
            print(gen+1,'selected',row_best['clearance_m'],'highest',high['row']['clearance_m'],flush=True)
        # Freeze the highest on a separately selected development set, before independent qualification.
        picks = [p_best, np.zeros(30)]; seen = {p.tobytes() for p in picks}; archive=[]
        for file in sorted(folder.glob('generation-*.json')):
            batch=json.loads(file.read_bytes()); archive.extend(zip(batch['trials'],batch['parameters']))
        for r,raw in sorted(archive,key=lambda x:candidate_rank(x[0],TARGET),reverse=True):
            p=np.array(raw)
            if p.tobytes() not in seen and not verdict(r):
                picks.append(p); seen.add(p.tobytes())
                if len(picks)==24:break
        seeds=(TRAINING_SEED,*VALIDATION_SEEDS)
        results=list(pool.map(evaluate,[(warp(origin,p),s) for p in picks for s in seeds]))
        groups = [results[i:i+len(seeds)] for i in range(0,len(results),len(seeds))]
        idx=max(range(len(picks)),key=lambda i:min(candidate_rank(r,TARGET) for r in groups[i]))
        weights=warp(origin,picks[idx]); path=folder/'actor.npy'; np.save(path,weights,allow_pickle=False)
        write_json(folder/'training.json',dict(sha256=sha256(path),parent_sha256=SOURCE_SHA,min_clearance_m=TARGET,
            generations=GENS,population=SIZE,training_seed=TRAINING_SEED,development_seeds=seeds,selected=idx,
            selected_params=picks[idx].tolist(),development_trials=groups,highest_observed=high['row'],
            search_trials=1+GENS*SIZE,development_trials_count=len(results)))

if __name__=='__main__':search()
