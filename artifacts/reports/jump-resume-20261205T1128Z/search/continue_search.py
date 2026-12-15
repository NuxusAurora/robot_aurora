"""Resume phase-weight evolution from a completed guarded search; commit each generation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from shoot import FILE, SCALE3, init, worker
from core.memory.missions import write_json


def scores(row, end):
    height = min(6.5, max(row['raw'] * 1000., -.3))
    air = min(row['flight'] / 10., 1.)
    landed = row['contact'] is not None
    post = min(row['post'] / 100., 1.)
    survived = not row['trip'] and row['steps'] == end
    mobile = max(0., row['drift'] - .042) * 55.
    speed = max(0., row['end_speed'] - 2.)
    form = abs(row['launch_vx']) * 1.8 + abs(row['launch_pitch']) * 3. + abs(row['land_vz']) * .9
    fall = .25 * min(speed, 1.) + .4 * row['corrective'] + mobile
    safety = post * 2.6 + 1.2 * survived - fall
    return [
        min(height,5.8) + air*.15 + safety*.35 - form*.27,
        min(height,5.4)*.60 + air*.3 + safety*1.4 - form*.55,
        min(height,3.0)*.46 + air*.4 + safety*1.9 - form*.9,
        min(height,2.0)*.45 + air*.25 + safety*1.6 + survived*2.5 - form*.6,
        height*.45 + air*.1 + safety*.50 - form*1.8 - (not landed)*.55,
    ]


def metrics(row):
    return {k:v for k,v in row.items() if k!='rows'}


def run(label, source, prefix, end_index, end, seed, generations, workers, count):
    path = FILE / label
    path.mkdir(exist_ok=True)
    anchor = np.array(json.loads((FILE / source).read_text())['angles'])
    latest = path / 'checkpoint.json'
    rng = np.random.default_rng(seed)
    halls = [[] for _ in range(5)]
    start = 0
    if latest.exists():
        state = json.loads(latest.read_text())
        rng.bit_generator.state = state['rng']
        halls = state['halls']
        start = state['next']
    center = np.arange(prefix,end_index)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(anchor,prefix,71311)) as pool:
        for gen in range(start,generations):
            population = []
            for i in range(count):
                mode = i % len(halls)
                bank = halls[mode if rng.random() < .8 else rng.integers(len(halls))]
                if bank and (i > 0 or gen%4):
                    index = min(int(rng.exponential(3.2)), len(bank)-1)
                    p = np.array(bank[index]['angles'])
                else:
                    p = anchor.copy()
                if gen or i:
                    noise = np.zeros((len(center), 3))
                    amp = rng.choice([.0025,.006,.015,.035,.07,.12],p=[.12,.20,.27,.24,.12,.05])
                    for _ in range(rng.integers(1,6)):
                        loc = rng.uniform(prefix-.5,end_index-.5)
                        radius = rng.uniform(.6,6.)
                        noise += np.exp(-.5*((center-loc)/radius)**2)[:,None] * rng.normal(0,amp,3)
                    p[prefix:end_index] += noise
                    p = np.clip(p, -SCALE3, SCALE3)
                population.append(p)
            for p,row in zip(population, pool.map(worker,[(p,end) for p in population],chunksize=2)):
                item = dict(angles=p.tolist(), metrics=metrics(row), generation=gen)
                for j,score in enumerate(scores(row,end)):
                    halls[j].append(dict(item, score=score))
                if (row['steps']==end and not row['trip'] and row['flights']==1 and row['flight']>=10
                        and row['peak']>=.005 and not row['corrective'] and row['drift']<=.05):
                    win = path/'prefix-pass.json'
                    if not win.exists():
                        write_json(win, item)
            for j,bank in enumerate(halls):
                unique={}
                for item in sorted(bank, key=lambda b:b['score'], reverse=True):
                    r=item['metrics']
                    key=(round(item['score'],6),r['steps'],round(r['peak'],6))
                    unique.setdefault(key,item)
                    if len(unique)==15: break
                halls[j]=list(unique.values())
                write_json(path/f'best-{j}.json',halls[j][0])
            write_json(latest,dict(next=gen+1,rng=rng.bit_generator.state,halls=halls))
            if gen%5==0 or gen+1==generations:
                print(gen+1,[(round(h[0]['metrics']['peak']*1000,2),h[0]['metrics']['steps'],
                      h[0]['metrics']['post'],round(h[0]['metrics']['drift'],3)) for h in halls],flush=True)
            if (path/'prefix-pass.json').exists(): break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('source')
    for key in ['prefix','end_index','end','seed','generations','workers','count']:
        p.add_argument(key,type=int)
    run(**vars(p.parse_args()))
