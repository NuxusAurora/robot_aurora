"""Fit and search phase-network weights using the leg stages annotated from the video."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from measure import END, measure
from core.locomotion.protocol import SCALE
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, PhaseJumpActor

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent/'jump-025m-20261205/workbench/actor.npy'
BASELINE_HASH = 'b8c84eebe8e46041c612f3b807b2947d54f8c73f9ba0c4d515b8b1d21d38ab64'
RNG_SEED, TRAINING_SEED = 40627, 73109
DEVELOPMENT_SEEDS = (TRAINING_SEED, 73511, 73521)
SAGITTAL_SCALE = SCALE[[0, 3, 4]]
GRID = PhaseJumpActor.CENTERS * 2
# Approximate times since visible crouch onset. Target angles are original engineering estimates.
VIDEO_TIMES = np.array([0., .39, .47, .57, .79, 1.02, 1.21, 1.60, 2.])
RETIMED_TIMES = np.array([0., .55, .68, .95, 1.16, 1.40, 1.56, 1.88, 2.])
OFFSETS_RAD = np.array([[0., 0., 0.], [-.36, .62, -.24], [-.35, .57, -.27],
                        [.06, -.30, .17], [-.21, .30, -.10], [-.30, .47, -.20],
                        [-.29, .54, -.24], [0., 0., 0.], [0., 0., 0.]])
PERTURB_TIMES = np.array([.47, .79, 1.10, 1.36])


def teacher(timeline=VIDEO_TIMES, amplitude=1.):
    """Fit a bounded RBF network to the proposed sagittal-leg keyframes."""
    values = np.column_stack([np.interp(GRID, timeline, joint) for joint in OFFSETS_RAD.T])
    weights = np.zeros(PhaseJumpActor.SHAPE)
    weights[:, :100] = (values * amplitude / SAGITTAL_SCALE).T
    return weights


def structured_weights(parent, parameters):
    blend, shift, *residual = parameters
    target = teacher(RETIMED_TIMES)
    weights = parent * (1 - blend) + target * blend
    bumps = np.exp(-.5 * ((GRID - (PERTURB_TIMES + shift)[:, None]) / .095) ** 2)
    weights[:, :100] += np.array(residual).reshape(3, 4) @ bumps
    return weights


def evaluate(weights, *, seed):
    return measure(JumpActor.from_weights(weights), seed)


def stable(row):
    return (row['trip_reason'] is None and row['verified_steps'] == END and row['initial_quiet']
            and row['flights'] == 1 and row['feet_forward_at_touch_m'] is not None
            and not row['corrective_step'] and row['quiet_stop_s'] == 2.)


def objective(row):
    if not row['flights']:
        return -1. + .0002 * row['verified_steps'] + .1 * row['crouch_m']
    advance = min(row['feet_forward_at_touch_m'] or [0.])
    flight_advance = row['min_foot_forward_in_air_m'] or 0.
    if stable(row):
        return 2. + 5 * min(advance, flight_advance) + row['clearance_m']
    # Preserve a separate takeoff line of exploration even before a landing works.
    return (.4 * min(.8, row['com_takeoff_vx_m_s']) + row['com_forward_in_air_m']
            + row['clearance_m'] + .15 * row['quiet_stop_s'] - .15 * bool(row['trip_reason']))


def search(output, workers, generations, population, local=False):
    output.mkdir(parents=True, exist_ok=False)
    parent = JumpActor.load(BASELINE, BASELINE_HASH).weights
    references = {'baseline': parent, 'video_timing': teacher(), 'retimed': teacher(RETIMED_TIMES),
                  'retimed_half_amplitude': teacher(RETIMED_TIMES, .5)}
    rng = np.random.default_rng(RNG_SEED)
    incumbent = np.zeros(14)
    speculative = incumbent.copy()
    elites = [incumbent]
    library = [incumbent]
    stats = []

    with ProcessPoolExecutor(max_workers=workers) as pool:
        reference_rows = list(pool.map(partial(evaluate, seed=TRAINING_SEED), references.values()))
        incumbent_score = objective(reference_rows[0])
        speculative_score = -np.inf
        for generation in range(generations):
            batch = []
            for i in range(population):
                center = (incumbent, speculative, elites[i % len(elites)])[i % 3]
                scales = (.00025, .001, .003, .008) if local else (.025, .06, .14, .28)
                sigma = scales[(i // 3) % 4] / (1 + generation * .06)
                values = center + rng.normal(0., sigma, len(center))
                if local:
                    values[1] += rng.normal(0., .025)
                elif i % 6 == 0:
                    values[0] = rng.uniform(0., .95)
                batch.append(np.clip(values, [0., -.23] + [-.7]*12, [1., .23] + [.7]*12))
            rows = list(pool.map(partial(evaluate, seed=TRAINING_SEED),
                                 [structured_weights(parent, p) for p in batch]))
            order = sorted(range(len(rows)), key=lambda i: objective(rows[i]), reverse=True)
            elites = [batch[i] for i in order[:min(5, population)]]
            library.extend(elites)
            if objective(rows[order[0]]) > incumbent_score:
                incumbent, incumbent_score = batch[order[0]], objective(rows[order[0]])
            viable_air = [i for i, row in enumerate(rows) if row['flights']]
            if viable_air:
                i = max(viable_air, key=lambda j: rows[j]['com_forward_in_air_m'])
                advance = rows[i]['com_forward_in_air_m']
                if advance > speculative_score:
                    speculative, speculative_score = batch[i], advance
            trips = sum(bool(row['trip_reason']) for row in rows)
            stats.append(dict(generation=generation + 1, trials=rows, parameters=[p.tolist() for p in batch]))
            print(f'generation {generation + 1}: {trips}/{len(rows)} trips, best {incumbent_score:.4f}', flush=True)
        candidates = [structured_weights(parent, p) for p in library]
        development_blocks = [list(pool.map(partial(evaluate, seed=s), candidates)) for s in DEVELOPMENT_SEEDS]
        groups = list(zip(*development_blocks, strict=True))
    selected = max(range(len(groups)), key=lambda i: min(map(objective, groups[i])))
    path = output/'actor.npy'
    np.save(path, candidates[selected], allow_pickle=False)
    for name in ('video_timing', 'retimed', 'retimed_half_amplitude'):
        np.save(output/f'{name}.npy', references[name], allow_pickle=False)
    write_json(output/'training.json', dict(
        baseline_sha256=BASELINE_HASH, weight_sha256=sha256(path), rng_seed=RNG_SEED, training_seed=TRAINING_SEED,
        local=local,
        development_seeds=DEVELOPMENT_SEEDS, references=dict(zip(references, reference_rows, strict=True)),
        generations=stats, selected=selected, selected_parameters=library[selected].tolist(),
        selection=[dict(parameters=p.tolist(), trials=rows) for p, rows in zip(library, groups, strict=True)]))
    print(json.dumps(dict(selected=selected, weight_sha256=sha256(path), metrics=groups[selected])), flush=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--generations', type=int, default=8)
    parser.add_argument('--population', type=int, default=18)
    parser.add_argument('--local', action='store_true', help='Try smaller changes around supported takeoff.')
    args = parser.parse_args()
    if min(args.workers, args.generations, args.population) < 1:
        parser.error('workers, generations and population must be positive')
    search(**vars(args))
