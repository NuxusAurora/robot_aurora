"""Search frozen RBF jump policies against a specified minimum sole clearance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import partial
import json
import os
from pathlib import Path

import numpy as np

from core.evaluator.jump import QUALIFICATION_SEEDS, clearance_threshold, verdict
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor, PhaseJumpActor, trial

# Opposite ends of the training pitch interval, reserved for choosing an incumbent before qualification.
DEVELOPMENT_SEEDS = (856271, 856217)


def _rollout(weights, *, seed):
    return trial(JumpActor.from_weights(weights), seed)


def _current_measurement(weights, row, seed):
    if 'first_body_contact_step' not in row:
        return _rollout(weights, seed=seed)
    return row


def candidate_rank(row, threshold):
    # Feasible single jumps get priority, even when all heights miss the new goal.
    return (not verdict(row, threshold), not verdict(row), not row['safety_trip'],
            row['steps'] == 2250, row['quiet_ticks'] == 1000, row['clearance_m'], -row['drift_m'])


def _frontier(row):
    # Explore some higher takeoffs whose landings still need work. Only candidate_rank selects the final actor.
    return row['clearance_m'], row['steps'], row['quiet_ticks'], -row['drift_m']


def _proposals(stable, high, population, rng):
    grid = np.arange(100)
    out = []
    # Mirrored perturbations at several scales also explore deeper countermovements and earlier tucks.
    for i in range(population // 2):
        parent = high if i % 4 == 2 else stable
        delta = np.zeros_like(parent)
        if i % 4 == 3:
            centers = np.linspace(0, 99, 8) + rng.uniform(-3., 3., 8)
            width = rng.uniform(4., 11.)
            amplitude = rng.choice([.03, .09, .20, .40])
        else:
            centers = rng.uniform(30, 62, 3) if i % 4 == 0 else rng.uniform(4, 96, 5)
            width = rng.uniform(.8, 6.)
            amplitude = rng.choice([.001, .003, .009, .025, .07])
        basis = np.exp(-.5 * ((grid - centers[:, None]) / width) ** 2)
        delta[:, :100] = amplitude * rng.normal(size=(3, len(centers))) @ basis
        if i % 4 == 1:
            delta[:, -4:] = rng.normal(0., amplitude / 4, (3, 4))
        out.extend((parent + delta, parent - delta))
    return out


def search(directory, parent, parent_sha256, seed, min_clearance_m, *, generations=32, population=24,
           workers=6, development_seeds=()):
    threshold = clearance_threshold(min_clearance_m)
    if generations < 1 or population < 2 or population % 2 or workers < 1:
        raise ValueError('expected positive generations, workers and an even population')
    seeds = [seed, *development_seeds]
    if len(set(seeds)) != len(seeds) or set(seeds).intersection(QUALIFICATION_SEEDS):
        raise ValueError('jump training seeds must be distinct from each other and qualification')
    actor = JumpActor.load(parent, parent_sha256)
    if not isinstance(actor, PhaseJumpActor):
        raise ValueError('phase search requires a phase-feedback jump parent')
    settings = dict(method='mirrored-phase-search-v1', seed=seed, parent_sha256=parent_sha256,
                    min_clearance_m=threshold, generations=generations, population=population)
    if development_seeds:
        settings['development_seeds'] = list(development_seeds)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'search.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _search_locked(directory, actor, settings, workers)


def _search_locked(directory, actor, settings, workers):
    seed, threshold = settings['seed'], settings['min_clearance_m']
    population, generations = settings['population'], settings['generations']
    checkpoint = directory/'checkpoint.json'
    initial = directory/'initial.json'
    manifest = directory/'training.json'
    model = directory/'actor.npy'
    if manifest.is_file():
        saved = json.loads(manifest.read_bytes())
        if any(saved.get(k) != v for k, v in settings.items()) or sha256(model) != saved['sha256']:
            raise ValueError('finished jump search does not match this experiment')
        return directory
    rng = np.random.default_rng(seed)
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_bytes())
        if saved['settings'] != settings:
            raise ValueError('jump search checkpoint belongs to another experiment')
        start = saved['generation']
        stable, high = (np.asarray(saved[key]['weights']) for key in ('stable', 'high'))
        stable_row, high_row = (saved[key]['measurement'] for key in ('stable', 'high'))
        stable_row = _current_measurement(stable, stable_row, seed)
        high_row = _current_measurement(high, high_row, seed)
        if _frontier(stable_row) > _frontier(high_row):
            high, high_row = stable, stable_row
        rng.bit_generator.state = saved['rng']
    else:
        start = 0
        stable = high = actor.weights
        if initial.is_file():
            record = json.loads(initial.read_bytes())
            if record['settings'] != settings:
                raise ValueError('jump search checkpoint belongs to another experiment')
            stable_row = high_row = _current_measurement(actor.weights, record['measurement'], seed)
        else:
            if any(p.name != 'search.lock' and not p.name.startswith('.initial.json-') for p in directory.iterdir()):
                raise ValueError('expected an empty jump search directory')
            stable_row = high_row = trial(actor, seed)
            write_json(initial, dict(settings=settings, measurement=stable_row))
    rollout = partial(_rollout, seed=seed)
    finished = start
    development = {}
    development_seeds = settings.get('development_seeds', [])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(start + 1, generations + 1):
            if not development_seeds and not verdict(stable_row, threshold):
                break
            candidates = _proposals(stable, high, population, rng)
            rows = list(pool.map(rollout, candidates))
            for weights, row in zip(candidates, rows, strict=True):
                if candidate_rank(row, threshold) > candidate_rank(stable_row, threshold):
                    stable, stable_row = weights, row
                if _frontier(row) > _frontier(high_row):
                    high, high_row = weights, row
            batch = dict(generation=generation, trials=rows)
            if development_seeds:
                batch.update(selected=stable_row, selected_weights=stable.tolist())
            write_json(directory/f'generation-{generation:03d}.json', batch)
            write_json(checkpoint, dict(settings=settings, generation=generation, rng=rng.bit_generator.state,
                stable=dict(weights=stable.tolist(), measurement=stable_row),
                high=dict(weights=high.tolist(), measurement=high_row)))
            print(f'generation {generation}: selected {stable_row["clearance_m"]:.6f} m, '
                  f'highest observed {high_row["clearance_m"]:.6f} m', flush=True)
            finished = generation
        if development_seeds:
            weights = [actor.weights]
            training_rows = [_current_measurement(actor.weights, json.loads(initial.read_bytes())['measurement'], seed)]
            seen = {actor.weights.tobytes()}
            for gen in range(1, finished + 1):
                batch = json.loads((directory/f'generation-{gen:03d}.json').read_bytes())
                candidate = np.array(batch['selected_weights'])
                if candidate.tobytes() not in seen:
                    seen.add(candidate.tobytes())
                    weights.append(candidate)
                    training_rows.append(_current_measurement(candidate, batch['selected'], seed))
            cases = [training_rows, *(list(pool.map(partial(_rollout, seed=s), weights)) for s in development_seeds)]
            groups = list(zip(*cases, strict=True))
            best = max(range(len(weights)), key=lambda i: min(candidate_rank(r, threshold) for r in groups[i]))
            stable, stable_row = weights[best], training_rows[best]
            development = dict(development_trials_run=len(weights)*len(development_seeds),
                               selection_trials=groups, selected_index=best)
    with (directory/'.candidate.tmp').open('wb') as out:
        np.save(out, stable, allow_pickle=False)
        out.flush()
        os.fsync(out.fileno())
    (directory/'.candidate.tmp').replace(model)
    write_json(manifest, dict(settings, sha256=sha256(model), generations_run=finished,
        trials_run=1 + population * finished, selected=stable_row, highest_observed=high_row, **development))
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('parent', type=Path)
    parser.add_argument('--parent-sha256', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--min-clearance-m', type=float, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    search(**vars(args))
