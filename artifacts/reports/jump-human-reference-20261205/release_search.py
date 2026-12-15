"""Refine the push-off and knee tuck of the human-reference G1 candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from human_jump import TARGET_M, JumpActor, frozen_variants, replay
from evaluate import ACTION_TICKS, STAND_TICKS
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import PhaseJumpActor

TRAIN = 93027
DEVELOPMENT = (93217, 93229)
HOLDOUT = (93307, 93319, 93323, 93329, 93337, 93371, 93377, 93383)
PHASE = PhaseJumpActor.CENTERS
OBJECTIVES = ('height', 'push_off')
RNG_SEED = 684251


class Candidate(NamedTuple):
    name: str
    weights: np.ndarray
    row: dict


def score(row, objective):
    if not row['confirmed']:
        return (0, row['max_ground_upward_m_s'])
    clearance = row['clearance_m']
    if objective == 'push_off':
        return (1, clearance + 3 * row['com_rise_m'])
    return (1, clearance)


def perturb(weights, launch, rng, scale, objective):
    knots = launch + np.array([-.112, -.072, -.033, -.010, .014, .035, .066])
    width = rng.uniform(.012, .042)
    basis = np.exp(-.5 * ((PHASE[None, :] - knots[:, None]) / width) ** 2)
    amplitudes = rng.standard_normal((3, len(knots)))
    if objective == 'push_off':
        amplitudes[:, 4:] *= .45
    else:
        amplitudes[:, :2] *= .55
    tuned = weights.copy()
    shape = np.exp(-.5 * ((PHASE - launch + .021) / .063) ** 2)
    for joint, shift in enumerate(rng.normal(0., .036 * scale, 3)):
        tuned[joint, :len(PHASE)] = np.interp(PHASE + shift * shape, PHASE, weights[joint, :len(PHASE)])
    tuned[:, :len(PHASE)] += scale * (amplitudes @ basis)
    tuned[:, len(PHASE):] += scale * .09 * rng.standard_normal((3, 4))
    return tuned


def search(reference, output, workers, generations, population):
    if min(workers, generations, population) < 1 or population % 2:
        raise ValueError('positive counts and an even population are required')
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(RNG_SEED)
    variants = frozen_variants(reference)
    anchors = {branch: variants[branch] for branch in ('hybrid_height', 'hybrid_thrust')}
    controls = dict(parent=variants['parent'], **anchors)
    parents = {name: JumpActor.load(*model).weights for name, model in anchors.items()}
    train = partial(replay, seed=TRAIN)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        archive = [Candidate(name, weights, row) for (name, weights), row in
                   zip(parents.items(), pool.map(train, parents.values()), strict=True)]
        for gen in range(1, generations + 1):
            leaders = {goal: sorted(archive, key=lambda c: score(c.row, goal), reverse=True)[:6]
                       for goal in OBJECTIVES}
            batch = []
            for i in range(population):
                goal = OBJECTIVES[i % len(OBJECTIVES)]
                elite = leaders[goal]
                candidate = elite[0 if i % 3 else int(rng.integers(len(elite)))]
                step = candidate.row['takeoff_step'] or 735
                launch = (step - STAND_TICKS) / ACTION_TICKS
                scale = (.012, .027, .057, .12, .20)[i // len(OBJECTIVES) % 5] / (1 + .031 * gen)
                batch.append(perturb(candidate.weights, launch, rng, scale, goal))
            rows = list(pool.map(train, batch))
            archive.extend(Candidate(f'g{gen:03d}-{i:02d}', weights, row)
                           for i, (weights, row) in enumerate(zip(batch, rows, strict=True)))
            best = {goal: max(archive, key=lambda c: score(c.row, goal)) for goal in OBJECTIVES}
            write_json(output / f'generation-{gen:03d}.json', {goal: dict(candidate=c.name, metrics=c.row)
                       for goal, c in best.items()})
            print(f'{gen:02d}: {sum(row["confirmed"] for row in rows)}/{len(rows)} jumps; ' +
                  ' | '.join(f'{goal} {c.row["clearance_m"]*1000:.2f} mm / '
                             f'{c.row["com_rise_m"]*1000:.2f} mm COM' for goal, c in best.items()), flush=True)
        shortlist = {c.name: c for c in archive[:len(parents)]}
        for goal in OBJECTIVES:
            top = sorted(archive, key=lambda c: score(c.row, goal), reverse=True)[:10]
            shortlist.update((c.name, c) for c in top)
        development = {name: [c.row] for name, c in shortlist.items()}
        for seed in DEVELOPMENT:
            rows = pool.map(partial(replay, seed=seed), (c.weights for c in shortlist.values()))
            for name, row in zip(shortlist, rows, strict=True):
                development[name].append(row)
        frozen = {}
        for goal in OBJECTIVES:
            name = max(shortlist, key=lambda name: min(score(row, goal) for row in development[name]))
            path = output / f'{goal}.npy'
            np.save(path, shortlist[name].weights, allow_pickle=False)
            controls[goal] = (path, sha256(path))
            frozen[goal] = dict(file=path.name, sha256=controls[goal][1],
                                candidate=name, development=development[name])
        write_json(output / 'training.json', dict(weights=frozen, seed=TRAIN, rng_seed=RNG_SEED,
            development_seeds=DEVELOPMENT, generations=generations, population=population,
            reference_hashes={name: digest for name, (_, digest) in controls.items()}))
        for name, (path, digest) in controls.items():
            actor = JumpActor.load(path, digest)
            trials = list(pool.map(partial(replay, actor.weights), HOLDOUT))
            write_json(output / f'holdout-{name}.json', dict(weights_sha256=digest, trials=trials,
                confirmed_trials=sum(row['confirmed'] for row in trials),
                target_trials=sum(row['confirmed'] and row['clearance_m'] >= TARGET_M for row in trials)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('reference', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--workers', type=int, default=8)
    cli.add_argument('--generations', type=int, default=18)
    cli.add_argument('--population', type=int, default=36)
    search(**vars(cli.parse_args()))
