"""Evolution of a residual readout from guarded walking outcomes; the flat parents are read-only."""
from functools import partial
import math

import numpy as np

from core.evaluator.slope_transfer import reasons, simulate
from core.locomotion.residual_footsteps import SHAPE, STRIDE, base_id, checkpoint
from core.memory.missions import write_json


GENERATIONS = 10
POPULATION = 8
TRAIN_SEED = 419137
SEARCH_SEED = 76193


def training_cases(degrees):
    return (dict(degrees=degrees, steps=2, first='right', seed=TRAIN_SEED),
            dict(degrees=degrees, steps=10, first='left', seed=TRAIN_SEED + 1))


def fitness(row, case):
    """Dense training score; only the independent walking verdict can qualify a model."""
    errors = reasons(row, case)
    score = 0.
    for p in row['phases']:
        flights = [f for f in p['flights'] if f['peak_m'] >= .005 or abs(f['airborne_dx_m']) >= .015]
        if not flights:
            continue
        flight = max(flights, key=lambda f: f['airborne_dx_m'])
        advance = max(0., min(flight['airborne_dx_m'] / .07, 1.))
        landing = math.exp(-abs(flight['lead_m'] - STRIDE) / .01)
        support = math.exp(-p['support_drift_m'] / .015 - p['support_loss_ticks'] / 25)
        clearance = min(1., flight['peak_m'] / .015) * min(1., flight['clear_ticks'] / 50)
        score += (advance + landing + support + clearance) / len(flights)
    score += .5 * row['hold_ticks'] / 1000
    return (not errors, score / case['steps'])


def mutations(center, generation, rng):
    """Paired opposite perturbations; both transfer arms use identical random draws."""
    directions = rng.normal(size=(POPULATION // 2, *SHAPE))
    scales = np.tile([.09, .045, .016, .12, .13, .05], 2)
    directions *= scales[None, :, None] * np.array([.75, 1., .65, .35, .35])
    # Include common joint offsets in the initial coordinate search, in both directions.
    if generation == 1:
        directions[:2] = 0.
        directions[0, [4, 10], 0] = .10
        directions[1, [0, 6], 0] = .08
    radius = .80 ** ((generation - 1) // 2)
    return [np.clip(center + sign * radius * direction, -.65, .65)
            for direction in directions for sign in (1., -1.)]


def run_training_trial(blobs, case, candidate):
    row = simulate(blobs, candidate, case)
    passed, score = fitness(row, case)
    return dict(candidate=candidate, case=case, passed=passed, score=score,
                reasons=reasons(row, case), trial=row)


def search(pool, blobs, start, degrees, directory, parent_sha256):
    directory.mkdir(parents=True, exist_ok=False)
    screen, target = training_cases(degrees)
    rng = np.random.default_rng(SEARCH_SEED)
    parent = base_id(blobs)
    if start['base_id'] != parent:
        raise ValueError('training parent mismatch')
    center = np.asarray(start['weights'], dtype=np.float32)
    best_rank = None
    ticks = trials = 0
    reached = False
    history = []
    for generation in range(GENERATIONS + 1):
        population = [center] if generation == 0 else mutations(center, generation, rng)
        candidates = [checkpoint(weights, parent) for weights in population]
        screens = list(pool.map(partial(run_training_trial, blobs, screen), candidates))
        order = sorted(range(len(screens)), key=lambda i: (screens[i]['passed'], screens[i]['score']),
                       reverse=True)
        indices = [i for i in order if screens[i]['passed']][:2]
        monitors = dict(zip(indices, pool.map(partial(run_training_trial, blobs, target),
                                              [candidates[i] for i in indices]), strict=True))
        observations = screens + list(monitors.values())
        ticks += sum(r['trial']['completed_ticks'] for r in observations)
        trials += len(observations)
        for i, trial in enumerate(screens):
            monitor = monitors.get(i)
            rank = (bool(monitor and monitor['passed']), trial['passed'],
                    monitor['score'] if monitor else -1., trial['score'])
            if best_rank is None or rank > best_rank:
                best_rank = rank
                center = np.asarray(candidates[i]['weights'], dtype=np.float32)
        reached = best_rank[0]
        write_json(directory / f'generation-{generation:02}.json',
                   dict(screens=screens, ten_step_trials=monitors, cumulative_ticks=ticks))
        history.append(dict(generation=generation, trials=trials, ticks=ticks, reached=reached,
                            best_rank=best_rank))
        print(f'{directory.name} generation {generation}: {trials} trials, {ticks} physics ticks, '
              f'best {best_rank}', flush=True)
        if reached:
            break
    frozen = checkpoint(center, parent) | dict(parent_sha256=parent_sha256, training_degrees=degrees)
    write_json(directory / 'candidate.json', frozen)
    result = dict(reached_training_target=reached, ticks_to_target=ticks if reached else None,
                  physics_ticks=ticks, trials=trials, history=history)
    write_json(directory / 'training.json', result)
    return result
