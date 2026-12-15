"""Matched physical searches using flat weights, slope weights, or slope weights and experience."""
from functools import partial
import hashlib
import json

import numpy as np

from core.evaluator.slope_memory import FIRST_ARCHIVE, qualify, suite, trial
from core.evaluator.slope_transfer import reasons
from core.evaluator.walking import STRIDE_TOLERANCE
from core.locomotion.residual_footsteps import MAX_SHORTENING, SHAPE, STRIDE, base_id, timed_checkpoint
from core.memory.missions import write_json
from evolution.experiments.slope_transfer import fitness


SEEDS = (283, 311, 353)
ARMS = ('flat', 'weights', 'experience')
GENERATIONS = 6
MAX_EARLY_SUBMISSIONS = 2


def movement_rank(row, case):
    errors = reasons(row, case)
    clean = 0
    deviations = []
    for p in row['phases']:
        flights = [f for f in p['flights'] if f['peak_m'] >= .005 or abs(f['airborne_dx_m']) >= .015]
        if len(flights) != 1 or p['support_loss_ticks'] or p.get('ended_airborne', True):
            continue
        f = flights[0]
        gap = abs(f['lead_m'] - STRIDE)
        deviations.append(gap)
        clean += int(f['clear_ticks'] >= 50 and f['airborne_dx_m'] >= .04 and gap <= STRIDE_TOLERANCE)
    others = [msg for msg in errors if not msg.startswith(('step ', 'confirmed '))]
    peak = max((p['support_drift_m'] for p in row['phases']), default=0.)
    other_pass = clean == case['steps'] and not others
    # Drift ranks candidates only after the other movement and stop conditions are met.
    quality = -1000. * peak if other_pass else float(fitness(row, case)[1])
    return (not errors, other_pass, clean, quality, -max(deviations, default=1.))


def historical_sensitivity():
    """Joint sensitivity from matched, opposite perturbations on the first slope only."""
    traces, digests = [], {}
    for name in ('generation-00.json', 'generation-01.json'):
        raw = (FIRST_ARCHIVE / name).read_bytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        traces.append(json.loads(raw)['screens'])
    if len(traces[0]) != 1 or len(traces[1]) != 8:
        raise ValueError('incomplete first-slope paired trials')
    origin = np.asarray(traces[0][0]['candidate']['weights'])
    gains = np.zeros(SHAPE[0])
    evidence = []
    for a, b in zip(traces[1][::2], traces[1][1::2], strict=True):
        if a['case'] != b['case'] or a['case']['degrees'] != 1. or a['case']['steps'] != 2:
            raise ValueError('historical trials are not a matched first-slope pair')
        da = np.asarray(a['candidate']['weights']) - origin
        db = np.asarray(b['candidate']['weights']) - origin
        if not np.allclose(da, -db, atol=1.e-7) or not np.linalg.norm(da):
            raise ValueError('historical perturbations are not opposite')
        outcomes = []
        for entry in (a, b):
            passed, score = fitness(entry['trial'], entry['case'])
            if passed != entry['passed'] or abs(score - entry['score']) > 1.e-8:
                raise ValueError('historical score mismatch')
            outcomes.append(4 * passed + score)
        power = (da * da).sum(axis=1)
        gains += abs(outcomes[1] - outcomes[0]) * power / power.sum()
        evidence.append(dict(outcomes=outcomes, physics_ticks=[e['trial']['completed_ticks'] for e in (a,b)]))
    return gains / max(float(gains.max()), 1.e-9), dict(files=digests, pairs=evidence)


def directions():
    # Each search arm can explore the same bilateral, support and swing joint directions.
    specs = [((4,10),0,.10), ((0,6),0,.075), ((3,9),0,.085),
             ((4,),1,.095), ((4,),2,.095), ((0,),1,.075), ((0,),2,.075),
             ((10,),2,.075), ((9,),1,.10), ((3,),2,.085),
             ((4,10),2,.075), ((0,6),2,.065), ((1,),2,.035), ((5,),2,.045)]
    bank = np.zeros((len(specs), *SHAPE))
    for i, (axes, feature, scale) in enumerate(specs):
        bank[i, list(axes), feature] = scale
    return bank


def proposals(center, memory, seed, generation):
    rng = np.random.default_rng([seed, generation, 0])
    axes_rng = np.random.default_rng([seed, generation, 1])
    weights = np.asarray(center['residual']['weights'])
    parent_id = center['residual']['base_id']
    clock = center['shortening']
    bank = directions()
    power = np.square(bank).sum(axis=2)
    sensitivity = power @ memory / power.sum(axis=1)
    probabilities = 1. + 3. * sensitivity
    order = list(axes_rng.choice(len(bank), size=len(bank), replace=False, p=probabilities/probabilities.sum()))
    if generation == 1:
        order = [0] + [i for i in order if i != 0]
    decay = .83 ** ((generation - 1) // 2)
    # Probe timing by itself in every arm, then probe paired joint changes at a common clock.
    offsets = rng.uniform([.15, .25], [.20, .31]) if clock < .04 else rng.uniform([-.09,.04],[-.04,.09])
    speed = lambda offset: float(np.clip(clock + offset * decay, 0., MAX_SHORTENING))
    result = [timed_checkpoint(weights, parent_id, speed(t)) for t in offsets]
    for j, direction in enumerate(order[:3]):
        radius = decay * rng.uniform(.65, 1.15) / (1. + sensitivity[direction])
        change = radius * bank[direction]
        offset = rng.uniform(.11, .23) if clock < .04 and j != 1 else rng.uniform(-.055, .055)
        for sign in (1., -1.):
            result.append(timed_checkpoint(np.clip(weights + sign*change, -.65, .65), parent_id, speed(offset)))
    return result


def training_trial(blobs, case, gait):
    row = trial(blobs, gait, case)
    return dict(gait=gait, case=case, rank=movement_rank(row, case), row=row)


def search_arm(pool, blobs, arm, replica, first, first_sha, memory, folder):
    folder.mkdir(parents=True, exist_ok=False)
    seed = SEEDS[replica]
    first_side = 'right' if replica % 2 == 0 else 'left'
    probe = dict(degrees=2., seed=6410000 + 2*seed, steps=2, first=first_side)
    monitor = dict(degrees=2., seed=probe['seed']+1, steps=10, first='left' if first_side=='right' else 'right')
    start_weights = np.zeros(SHAPE) if arm == 'flat' else first['weights']
    center = timed_checkpoint(start_weights, base_id(blobs), 0.)
    memory = memory if arm == 'experience' else np.zeros(SHAPE[0])
    write_json(folder/'start.json', dict(arm=arm, seed=seed, gait=center, memory=memory.tolist(),
                                        slope_parent=None if arm == 'flat' else first_sha))
    train_ticks = eval_ticks = ntrain = 0
    best_rank = None
    submissions = {}
    reached = False
    for generation in range(GENERATIONS + 1):
        population = [center] if generation == 0 else proposals(center, memory, seed, generation)
        rows = list(pool.map(partial(training_trial, blobs, probe), population))
        eligible = [i for i, r in enumerate(rows) if r['rank'][0]]
        long_run = None
        chosen = max(eligible, key=lambda i:rows[i]['rank']) if eligible else None
        if chosen is not None:
            long_run = pool.submit(training_trial, blobs, monitor, population[chosen]).result()
        trials = rows + ([long_run] if long_run else [])
        train_ticks += sum(r['row']['completed_ticks'] for r in trials)
        ntrain += len(trials)
        for i, r in enumerate(rows):
            full = long_run if i == chosen else None
            rank = (r['rank'][0], bool(full and full['rank'][0]), full['rank'] if full else (), r['rank'])
            if best_rank is None or rank > best_rank:
                center, best_rank = r['gait'], rank
        write_json(folder/f'round-{generation:02}.json', dict(probes=rows, monitor=long_run,
                   train_ticks=train_ticks, train_trials=ntrain))
        ready = long_run and long_run['rank'][0] and len(submissions) < MAX_EARLY_SUBMISSIONS
        # The assessor returns a binary pass to the search. Never resubmit identical weights.
        candidate = long_run['gait'] if ready and generation < GENERATIONS else center
        key = json.dumps(candidate, sort_keys=True)
        if (ready or generation == GENERATIONS) and key not in submissions:
            idx = len(submissions)
            path = folder / f'frozen-{idx}.json'
            write_json(path, candidate)
            decision = qualify(pool, blobs, path, folder / f'qualification-{idx}', suite(replica, idx))
            eval_ticks += decision['ticks']
            submissions[key] = (path.name, decision)
            reached = decision['passed']
        print(f'{folder.name} round {generation} trials {ntrain} training ticks {train_ticks} '
              f'best {best_rank[3][:4]} qualified {reached}', flush=True)
        if reached:
            center = candidate
            break
    path_name, decision = submissions[json.dumps(center, sort_keys=True)]
    confirmation = qualify(pool, blobs, folder/path_name, folder/'unseen',
                           suite(replica, 0, generalization=True))
    result = dict(arm=arm, seed=seed, reached=reached, frozen=path_name, sha256=decision['sha256'],
                  train_ticks=train_ticks, train_trials=ntrain, qualification_ticks=eval_ticks,
                  ticks_to_qualified=train_ticks+eval_ticks if reached else None,
                  submissions=len(submissions), final_decision=decision, unseen=confirmation)
    write_json(folder/'result.json', result)
    return result
