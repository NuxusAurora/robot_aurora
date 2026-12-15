"""Optimize linked sagittal jump phases for vertical push and a controlled landing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from experiment import AXIS_SCALE, GRID, THRESHOLD, TRAIN, full_trial, jump, verdict, write_json
from landing import vary, verify

BOUNDS = np.array([
    [.62, 1.58],  # squat knee
    [.40, .65],   # squat hip share
    [-.17, .13],  # squat foot angle
    [.21, .49],   # squat duration
    [.03, .17],   # squat hold time
    [.09, .24],   # extension time
    [.0, .20],    # residual knee bend at extension
    [-.24, .11],  # residual hip bend at extension
    [-.09, .67],  # ankle push at extension
    [.02, .16],   # delay to tuck onset
    [.08, .20],   # duration of tuck entry
    [.13, 1.25],  # tuck knee
    [.29, .77],   # tuck hip share
    [.04, .25],   # time from maximum tuck to landing position
    [.18, .87],   # landing knee
    [.40, .73],   # landing hip share
    [-.31, .21],  # landing foot angle
    [.055, .25],  # landing flexion hold time
    [.17, .45],   # return to stand time
])


def phase_weights(params, gain):
    values = BOUNDS[:, 0] + np.asarray(params) * np.diff(BOUNDS, axis=1)[:, 0]
    (knee, hip_share, foot, descent, hold, extension, end_knee, end_hip, push,
     tuck_delay, tuck_time, tuck_knee, tuck_share, to_land, land_knee, land_share,
     land_foot, land_hold, stand_time) = values
    bottom = .12 + descent
    extend = bottom + hold
    crest = extend + extension
    tuck_start = crest + tuck_delay
    tuck_end = tuck_start + tuck_time
    landing = tuck_end + to_land
    recovery = landing + land_hold
    times = [.0, .10, bottom, extend, crest, tuck_start, tuck_end, landing, recovery, recovery + stand_time]
    squat = [-knee * hip_share, knee, foot - knee * (1 - hip_share)]
    drive = [end_hip, end_knee, push]
    tuck = [-tuck_knee * tuck_share, tuck_knee, -tuck_knee * (1 - tuck_share)]
    land = [-land_knee * land_share, land_knee, land_foot - land_knee * (1 - land_share)]
    zero = [0., 0., 0.]
    poses = np.array([zero, zero, squat, squat, drive, drive, tuck, land, land, zero]).T
    weights = np.zeros(jump.PhaseJumpActor.SHAPE)
    for i, pose in enumerate(poses):
        weights[i, :len(GRID)] = np.interp(GRID, times, pose) / (AXIS_SCALE[i] * gain)
    return weights


def score(row, branch):
    height = row["clearance_m"]
    drift = row["drift_m"]
    grounded = row["first_body_contact_step"] is None and not row["safety_trip"]
    quiet = row["quiet_ticks"] / 1000
    one_flight = row["flights"] == 1
    score_height = min(.25, height) * 2.3
    recovery = .13 * grounded + .15 * quiet + .11 * (one_flight and not row["corrective_step"])
    if branch == "vertical":
        return (not verdict(row, THRESHOLD), score_height + recovery - 1.0 * min(.85, drift))
    return (not verdict(row, THRESHOLD), height >= .235, score_height + recovery - .87 * min(.85, drift))


def search(output, gain, workers, generations, seed):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    run_one = partial(full_trial, seed=TRAIN, gain=gain)
    params = np.clip(rng.normal(.5, .26, (64, len(BOUNDS))), 0., 1.)
    batch = [(p, phase_weights(p, gain)) for p in params]
    branches = ("vertical", "height")
    archive = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generations):
            rows = list(pool.map(run_one, [w for _, w in batch]))
            entries = {f"{generation:03}-{i:02}": (*p, r) for i, (p, r) in enumerate(zip(batch, rows, strict=True))}
            archive.update(entries)
            write_json(output / f"generation-{generation:03}.json", {key: row for key, (_, _, row) in entries.items()})
            groups = {b: sorted(archive, key=lambda k: score(archive[k][2], b), reverse=True)[:10] for b in branches}
            for branch, group in groups.items():
                key = group[0]
                params, weights, row = archive[key]
                np.save(output / f"{branch}.npy", weights, allow_pickle=False)
                write_json(output / f"{branch}.json", dict(candidate=key, params=params.tolist(), training=row))
                print(f"{generation:03} {branch} {row['clearance_m']:.4f} m drift={row['drift_m']:.4f} m "
                      f"quiet={row['quiet_ticks']} body={row['first_body_contact_step']} "
                      f"flights={row['flights']} step={row['corrective_step']}", flush=True)
            if not verdict(archive[groups["vertical"][0]][2], THRESHOLD):
                break
            batch = []
            for i in range(56):
                group = groups[branches[i % 2]]
                params, weights, _ = archive[group[rng.integers(len(group)) if i % 3 == 0 else 0]]
                scale = rng.choice([.015, .035, .060, .105, .21]) / (1. + .037 * generation)
                if i % 4 == 0:
                    distorted = vary(weights, rng, scale * .65, (i // 4) % 3)
                    batch.append((params, distorted))
                else:
                    proposed = np.clip(params + rng.normal(0., scale, len(BOUNDS)), 0., 1.)
                    delta = phase_weights(proposed, gain) - phase_weights(params, gain)
                    batch.append((proposed, weights + delta))
    for branch in branches:
        verify(output / f"{branch}.npy", output / f"review-{branch}.json", gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, default=2.)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=752773)
    search(**vars(parser.parse_args()))
