"""Search upward-launch policies inside the existing G1 simulation envelope."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "artifacts/reports"
sys.path[:0] = [str(ROOT), str(REPORTS / "jump-takeoff-only-20261205")]

from core.evaluator.jump import qualify
from core.locomotion.protocol import SCALE
from core.memory.missions import write_json
from core.memory.registry import sha256
from evaluate import rollout
from simulation.jump import JumpActor, PhaseJumpActor

TRAIN_SEED = 504241
HOLDOUT = (505103, 505201, 505213, 505283, 505301, 505319, 505327, 505333)
TARGET_M = .25
TIME = PhaseJumpActor.CENTERS * 2.
SCALES = SCALE[[0, 3, 4]]
SOURCES = (
    "jump-human-reference-20261205/release-search/height.npy",
    "jump-human-reference-20261205/release-search/push_off.npy",
    "jump-squat-20261205/height/impulse.npy",
    "jump-squat-20261205/height/technique.npy",
    "jump-takeoff-only-20261205/verified-search/thrust.npy",
    "jump-resume-20261205T1128Z/candidate-3/actor.npy",
)
OBJECTIVES = ("sole", "impulse", "grounded")


def score(row, objective):
    flight = row["confirmed"]
    sole, rise = row["clearance_m"], row["com_rise_m"]
    velocity = row["takeoff_vz_m_s"] or 0.
    ground = row["max_ground_upward_m_s"]
    if objective == "sole":
        return flight, sole, rise
    if objective == "impulse":
        return flight, velocity, sole
    return ground, flight, velocity


def counter_movement(rng):
    """Offline reference with a countermovement and an optional preceding load cycle."""
    position = np.zeros((3, len(TIME)))
    bottom = rng.uniform(.64, 1.21)
    rise = rng.uniform(.23, .61)
    knee = rng.uniform(.35, .80)
    squat = np.array([-rng.uniform(.28, .73) * knee, knee, -rng.uniform(.26, .66) * knee])
    push = np.array([rng.uniform(-.16, .37), 0., rng.uniform(-.10, .44)])
    tuck = np.array([-rng.uniform(.05, .48), rng.uniform(.22, .80), rng.uniform(-.50, .25)])
    pre = squat * rng.uniform(.0, .75)
    for joint in range(3):
        jitter = rng.uniform(-.07, .07)
        low = bottom + jitter
        peak = low + rise + rng.uniform(-.10, .07)
        position[joint] = np.interp(
            TIME, [0., .20, .40, low, peak, peak + .09, peak + .20, peak + .42],
            [0., pre[joint], 0., squat[joint], push[joint], push[joint], tuck[joint], 0.],
        )
    weights = np.zeros(PhaseJumpActor.SHAPE)
    weights[:, :len(TIME)] = position / SCALES[:, None]
    return weights


def perturb(weights, row, rng, scale, focus):
    result = weights.copy()
    launch = ((row["takeoff_step"] or 945) - 250) * .002
    if focus == 0:
        centers = rng.uniform(.06, 1.93, 5)
        width = rng.uniform(.035, .14)
    elif focus == 1:
        centers = launch + np.linspace(-.38, .16, 5) + rng.uniform(-.04, .04, 5)
        width = rng.uniform(.022, .090)
    else:
        centers = launch + np.linspace(-.80, .06, 5) + rng.uniform(-.08, .08, 5)
        width = rng.uniform(.055, .17)
    bump = np.exp(-.5 * ((TIME[None, :] - centers[:, None]) / width) ** 2)
    result[:, :len(TIME)] += scale * (rng.normal(size=(3, len(centers))) @ bump)
    result[:, len(TIME):] += .25 * scale * rng.normal(size=(3, 4))
    return result


def trial_weights(weights, seed=TRAIN_SEED):
    return rollout(PhaseJumpActor(weights), seed)


def main(output, generations, population, workers, rng_seed, refine_from=None):
    if min(generations, workers) < 1 or population < len(SOURCES):
        raise ValueError("expected positive generations and workers, and room for all parents")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(rng_seed)
    parents = [REPORTS / source for source in SOURCES]
    batch = [JumpActor.load(path, sha256(path)).weights for path in parents]
    method = "countermovement-and-launch-timing"
    if refine_from is None:
        batch += [counter_movement(rng) for _ in range(population - len(batch))]
    else:
        sys.path.insert(0, str(REPORTS / "jump-squat-20261205"))
        from reachable_reference import refit

        parents = [refine_from / f"{name}.npy" for name in OBJECTIVES]
        batch = [JumpActor.load(path, sha256(path)).weights for path in parents]
        refitted = [refit(weights, TRAIN_SEED) for weights in batch]
        batch.extend(refitted)
        batch += [perturb(refitted[i % len(refitted)], {"takeoff_step": 735}, rng, .018, i % 3)
                  for i in range(population - len(batch))]
        method = "reachable-target-refinement"
    write_json(output / "settings.json", dict(
        method=method, rng_seed=rng_seed, train_seed=TRAIN_SEED, holdout_seeds=HOLDOUT, target_m=TARGET_M,
        generations=generations, population=population,
        parents={str(path.resolve().relative_to(ROOT)): sha256(path) for path in parents},
    ))
    archive = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generations):
            rows = list(pool.map(trial_weights, batch))
            entries = [(f"{generation:03}-{i:02}", w, row)
                       for i, (w, row) in enumerate(zip(batch, rows, strict=True))]
            archive.extend(entries)
            write_json(output / f"generation-{generation:03}.json",
                       {key: row for key, _, row in entries})
            leaders = {obj: sorted(archive, key=lambda x: score(x[2], obj), reverse=True)[:7]
                       for obj in OBJECTIVES}
            for objective, group in leaders.items():
                key, weights, row = group[0]
                np.save(output / f"{objective}.npy", weights, allow_pickle=False)
                write_json(output / f"{objective}.json", dict(candidate=key, measurement=row))
            height = leaders["sole"][0][2]["clearance_m"]
            thrust = leaders["impulse"][0][2]["takeoff_vz_m_s"] or 0.
            print(f"{generation:03} sole={height:.6f} m takeoff={thrust:.6f} m/s", flush=True)
            if height >= TARGET_M:
                break
            batch = []
            for i in range(population):
                objective = OBJECTIVES[i % len(OBJECTIVES)]
                if refine_from is None and i % 11 == 0:
                    batch.append(counter_movement(rng))
                    continue
                group = leaders[objective]
                _, weights, row = group[0 if i % 3 else rng.integers(len(group))]
                scales = (.018, .045, .085, .15, .28, .44) if refine_from is None else (.001, .003, .007, .016, .034, .07)
                scale = rng.choice(scales) / (1. + .045 * generation)
                batch.append(perturb(weights, row, rng, scale, i % 5 % 3))
        frozen = {name: output / f"{name}.npy" for name in OBJECTIVES}
        for name, path in frozen.items():
            digest = sha256(path)
            actor = JumpActor.load(path, digest)
            rows = list(pool.map(trial_weights, [actor.weights] * len(HOLDOUT), HOLDOUT))
            write_json(output / f"holdout-{name}.json", dict(model=digest, target_m=TARGET_M, trials=rows))
            qualify(path, digest, output / f"qualification-{name}", TARGET_M)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rng-seed", type=int, default=1842139)
    parser.add_argument("--refine-from", type=Path)
    main(**vars(parser.parse_args()))
