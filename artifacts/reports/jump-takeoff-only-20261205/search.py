"""Explore faster push-off and leg retraction without a landing term in selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from evaluate import HOLDOUT_SEEDS, MIN_COM_RISE_M, TARGET_M, JumpActor, rollout
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import PhaseJumpActor

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'jump-torque-recovery-20261205/verified-search'
PARENT_SHA = '09f8ecb3834ac3c462746994b38fe8ea6cc32fbcc98d15593d0557b1602d1276'
DEVELOPMENT_SEEDS = (64171, 64217)
PHASE = PhaseJumpActor.CENTERS
KNOTS = np.array([.14, .25, .34, .40, .44, .475, .505, .54, .585, .643, .715])


class Candidate(NamedTuple):
    name: str
    weights: np.ndarray
    row: dict


def flight_score(row, branch):
    if not row['confirmed']:
        return -.5 + .1 * min(1., row['max_ground_upward_m_s'])
    clearance = row['clearance_m']
    vz = row['takeoff_vz_m_s']
    com = row['com_rise_m']
    if branch == 'thrust':
        return vz ** 2 / (2 * 9.81)
    if branch == 'coupled':
        return clearance + com + vz ** 2 / (2 * 9.81)
    return clearance


def rollout_weights(weights, seed):
    return rollout(JumpActor.from_weights(weights), seed)


def perturb(weights, rng, scale, branch):
    width = rng.choice([.018, .033, .055])
    basis = np.exp(-.5 * ((PHASE[None, :] - KNOTS[:, None]) / width) ** 2)
    bumps = rng.normal(size=(3, len(KNOTS)))
    if branch == 'thrust':
        bumps[:, 8:] *= .35
    if branch == 'height':
        bumps[:, :4] *= .45
    speed = rng.uniform(.90, 1.11)
    shift = rng.normal(0., .018) * min(1., scale * 4)
    sample_phase = .475 + (PHASE - .475) / speed + shift
    candidate = weights.copy()
    if rng.random() < .35:
        candidate[:, :100] = [np.interp(sample_phase, PHASE, channel) for channel in weights[:, :100]]
    candidate[:, :100] += scale * (bumps @ basis)
    candidate[:, 100:] += scale * .15 * rng.normal(size=(3, 4))
    return candidate


def search(output, seed, rng_seed, generations, population, workers, initial=None):
    if min(generations, population, workers) < 1 or seed in {*DEVELOPMENT_SEEDS, *HOLDOUT_SEEDS}:
        raise ValueError('use positive counts and a training seed separate from development and holdout')
    output.mkdir(parents=True, exist_ok=False)
    parent = JumpActor.load(PREVIOUS/'actor.npy', PARENT_SHA).weights
    checkpoint = json.loads((PREVIOUS/'checkpoint.json').read_bytes())
    starting = [('stable_parent', parent), ('previous_height', np.array(checkpoint['high']['weights']))]
    if initial is not None:
        starting.append(('continuation', JumpActor.load(initial, sha256(initial)).weights))
    branches = ('height', 'thrust', 'coupled')
    rng = np.random.default_rng(rng_seed)
    archive = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measure = partial(rollout_weights, seed=seed)
        for (name, weights), row in zip(starting, pool.map(measure, [x[1] for x in starting]), strict=True):
            archive[name] = Candidate(name, weights, row)
        write_json(output/'initial.json', {name: x.row for name, x in archive.items()})
        for generation in range(1, generations + 1):
            by_branch = {b: sorted(archive.values(), key=lambda x: flight_score(x.row, b), reverse=True)[:5]
                         for b in branches}
            jobs = []
            for i in range(population):
                branch = branches[i % len(branches)]
                elite = by_branch[branch]
                center = elite[0] if i % 4 else elite[int(rng.integers(len(elite)))]
                scale = (.026, .061, .13, .28, .49)[(i // 3) % 5] / (1 + .035 * generation)
                jobs.append(perturb(center.weights, rng, scale, branch))
            rows = list(pool.map(measure, jobs))
            for i, (weights, row) in enumerate(zip(jobs, rows, strict=True)):
                name = f'g{generation:03d}-{i:02d}'
                archive[name] = Candidate(name, weights, row)
            leaders = {b: max(archive.values(), key=lambda x: flight_score(x.row, b)) for b in branches}
            write_json(output/f'generation-{generation:03d}.json', dict(
                trials=rows, leaders={b: dict(name=x.name, metrics=x.row, weights=x.weights.tolist())
                                     for b, x in leaders.items()}))
            high, thrust = leaders['height'].row, leaders['thrust'].row
            print(f'{generation:02d}: confirmed {sum(x["confirmed"] for x in rows)}/{len(rows)}, '
                  f'peak {1e3*high["clearance_m"]:.2f} mm, best takeoff velocity '
                  f'{(thrust["takeoff_vz_m_s"] or 0.):.3f} m/s', flush=True)
            if high['confirmed'] and high['clearance_m'] >= TARGET_M:
                dev = [rollout_weights(leaders['height'].weights, s) for s in DEVELOPMENT_SEEDS]
                if all(r['confirmed'] and r['clearance_m'] >= TARGET_M for r in dev):
                    break
        selection = {}
        for branch in branches:
            for x in sorted(archive.values(), key=lambda a: flight_score(a.row, branch), reverse=True)[:10]:
                selection[x.name] = [x.row]
        selection['stable_parent'] = [archive['stable_parent'].row]
        candidates = [archive[name] for name in selection]
        for other_seed in DEVELOPMENT_SEEDS:
            for x, row in zip(candidates, pool.map(partial(rollout_weights, seed=other_seed),
                                                   [c.weights for c in candidates]), strict=True):
                selection[x.name].append(row)
    controls = {}
    for branch in branches:
        choice = max(selection, key=lambda name: min(flight_score(r, branch) for r in selection[name]))
        path = output/f'{branch}.npy'
        np.save(path, archive[choice].weights, allow_pickle=False)
        controls[branch] = dict(candidate=choice, file=path.name, sha256=sha256(path), trials=selection[choice])
    write_json(output/'training.json', dict(seed=seed, rng_seed=rng_seed, generations=generation,
        population=population, development_seeds=DEVELOPMENT_SEEDS, parent_sha256=PARENT_SHA,
        initial_sha256=sha256(initial) if initial else None, min_com_rise_m=MIN_COM_RISE_M,
        controls=controls, selection=selection))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=875191)
    parser.add_argument('--rng-seed', type=int, default=64319)
    parser.add_argument('--generations', type=int, default=30)
    parser.add_argument('--population', type=int, default=36)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--initial', type=Path)
    search(**vars(parser.parse_args()))
