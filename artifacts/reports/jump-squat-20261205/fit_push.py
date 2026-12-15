"""Estimate local changes in measured push-off mechanics from paired guarded trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from train_squat import DEVELOPMENT, GRID, TRAIN, repair_rank
from squat_metrics import DT, JumpActor, LINK_MINIMUM, MINIMUM, STAND_TICKS, replay
from reachable_reference import refit
from core.memory.missions import write_json
from core.memory.registry import sha256

CRITERIA = MINIMUM | LINK_MINIMUM


def margins(row, terminal=False):
    m = row['technique']
    signals = [m[k]/threshold for k, threshold in CRITERIA.items()]
    if terminal:
        i = list(CRITERIA).index('late_extension_s')
        signals[i] = 1.+.3*np.arcsinh(m.get('terminal_signal', -10.)-1.)
    signals += [1.+(.007-m.get('push_reversal_m', .03))/.013,
                row['flight']['com_rise_m']/.0005, row['flight']['clearance_m']/.0016]
    return np.clip(signals, -2., 1.6)


def correction(jacobian, center):
    """Least-squares fit of deficient metrics, keeping nearby passing metrics feasible."""
    result = np.zeros(jacobian.shape[1])
    target = 1.045
    for _ in range(6):
        y = center + jacobian @ result
        active = (y < target) | ((center < target) & (y < 1.09))
        a = jacobian[active]
        if not len(a):
            break
        delta = np.linalg.lstsq(np.vstack([a, .016*np.eye(len(result))]),
                                np.r_[target-y[active], -.016*result], rcond=None)[0]
        result = np.clip(result + .65*delta, -4., 4.)
    return result


def features(row, iteration, terminal=False):
    m = row['technique']
    b, e = m['bottom_step'], m['last_support_step']
    p, t = m['reversal_steps']
    if t-p <= 10 or t > e-10:
        p, t = b+.58*(e-b), b+.83*(e-b)
    knots = np.array([b-25, b+30, (b+p)/2, p-23, (p+t)/2, t-10, e-20])
    if terminal:
        knots = e + np.array([-190,-142,-105,-76,-52,-31,-12])
    shift = (0., -.024, .022)[iteration%3]
    width = (.055, .09, .037, .12)[iteration%4]
    return np.exp(-.5*((GRID[None,:] - ((knots-STAND_TICKS)*DT+shift)[:,None])/width)**2)


def apply(weights, basis, coefficients, size):
    tuned = weights.copy()
    tuned[:, :len(GRID)] += size * (coefficients.reshape(3,-1) @ basis)
    return tuned


def fit(initial, output, workers, iterations, terminal=False):
    output.mkdir(parents=True, exist_ok=False)
    item = json.loads((initial/'training.json').read_bytes())['candidates']['technique']
    w = JumpActor.load(initial/item['file'], item['sha256']).weights
    w = refit(w, TRAIN, margin=.0022)
    train = partial(replay, seed=TRAIN, connected=True)
    row = train(w)
    rng = np.random.default_rng(41713)
    archive = [('initial',w,row)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for gen in range(iterations):
            basis = features(row, gen, terminal)
            size = (.012, .022, .009, .036, .016)[gen%5]
            ndim = 3*len(basis)
            directions = np.eye(ndim)
            probes = [apply(w, basis, sign*x, size) for x in directions for sign in (1.,-1.)]
            tests = list(pool.map(train, probes))
            center = margins(row, terminal)
            columns = []
            for plus, minus in zip(tests[::2], tests[1::2], strict=True):
                differences = []
                if plus['flight']['confirmed']:
                    differences.append(margins(plus,terminal)-center)
                if minus['flight']['confirmed']:
                    differences.append(center-margins(minus,terminal))
                columns.append(np.mean(differences, axis=0) if differences else np.zeros_like(center))
            j = np.asarray(columns).T
            direction = correction(j, center)
            proposals = [apply(w,basis,scale*direction,size) for scale in (.18,.4,.67,1.,1.45,2.1)]
            for _ in range(12):
                proposals.append(apply(w,basis,rng.uniform(.25,1.7)*direction +
                                       rng.normal(0.,.52,ndim),size))
            more = list(pool.map(train, proposals))
            batch = [(f'{gen:02}-{i:02}', weight, metrics) for i,(weight,metrics) in enumerate(
                     zip(probes+proposals, tests+more, strict=True))]
            archive.extend(batch)
            def selection(entry):
                r = entry[2]
                stage, value = repair_rank(r,'technique')
                if terminal and stage == 1 and 'late_extension_s' in r['technique']['reasons']:
                    value += .40*np.arcsinh(r['technique'].get('terminal_signal',-10.)-1.)
                return stage,value
            idx, w, row = max(archive, key=selection)
            write_json(output/f'generation-{gen:03}.json',dict(best=idx, trials=[r for _,_,r in batch]))
            print(gen, idx, row['technique']['reasons'], row['technique']['leg_work_share'],
                  row['technique']['push_reversal_m'], row['flight']['clearance_m'],flush=True)
            if row['technique']['passed']:
                break
        shortlist = sorted(archive, key=lambda c:repair_rank(c[2],'technique'), reverse=True)[:12]
        development = [[r] for _,_,r in shortlist]
        for seed in DEVELOPMENT:
            rows = pool.map(partial(replay, seed=seed, connected=True), (w for _,w,_ in shortlist))
            for trials, r in zip(development,rows,strict=True):
                trials.append(r)
    best = max(range(len(shortlist)), key=lambda i:min(repair_rank(r,'technique') for r in development[i]))
    idx,w,_ = shortlist[best]
    path = output/'technique.npy'
    np.save(path,w,allow_pickle=False)
    write_json(output/'training.json',dict(train_seed=TRAIN,development_seeds=DEVELOPMENT, rng_seed=41713,
        connected=True, terminal=terminal, technique_minimum=CRITERIA, evaluated=len(archive),initial_sha256=item['sha256'],
        candidates=dict(technique=dict(file=path.name,id=idx,sha256=sha256(path),development=development[best]))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('initial',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--iterations',type=int,default=12)
    cli.add_argument('--terminal',action='store_true')
    fit(**vars(cli.parse_args()))
