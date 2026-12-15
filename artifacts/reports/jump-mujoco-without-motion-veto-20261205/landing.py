"""Search landing recovery and verify deep vertical jumps on frozen weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np

from experiment import (
    ARTIFACTS, GRID, HOLDOUT, PARENT_FILES, QUALIFICATION_SEEDS, THRESHOLD, TRAIN,
    flight, full_trial, jump, sha256, template, verdict, write_json,
)

OBJECTIVES = ("balanced", "tall", "settled")


def fitness(row, branch):
    h = row["clearance_m"]
    drift = row["drift_m"]
    quiet = row["quiet_ticks"] / 1000
    one_flight = row["flights"] == 1
    no_fall = row["first_body_contact_step"] is None and not row["safety_trip"]
    no_step = one_flight and not row["corrective_step"]
    passed = not verdict(row, THRESHOLD)
    if branch == "tall":
        penalty = .6 * min(1.4, drift) + .17 * (not no_step)
        return passed, h >= .23, no_fall * .45 + quiet * .30 - penalty + min(h, .25)
    if branch == "settled":
        return passed, h > .09 and no_fall, quiet + .30 * no_step - .55 * min(drift, 1.3) + min(h, .25)
    return passed, (1.70 * min(h, .25) + .20 * no_fall + .20 * quiet
                    + .10 * no_step - .55 * min(drift, 1.3))


def vary(weights, rng, scale, focus):
    trial = weights.copy()
    if focus == 0:
        centers = rng.uniform(.12, 1.64, 8)
    elif focus == 1:
        centers = np.linspace(.71, 1.76, 7) + rng.uniform(-.08, .08, 7)
    else:
        centers = np.linspace(.28, 1.10, 7) + rng.uniform(-.06, .06, 7)
    width = rng.uniform(.034, .14)
    basis = np.exp(-.5 * ((GRID[None, :] - centers[:, None]) / width) ** 2)
    trial[:, :len(GRID)] += scale * (rng.normal(size=(3, len(centers))) @ basis)
    trial[:, len(GRID):] += rng.normal(0., scale * .15, (3, 4))
    return trial


def search(output, workers, generations, gain, previous=None):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(332201)
    seed_rng = np.random.default_rng(802231 if gain == 2. else 802227)
    parents = [ARTIFACTS / name for name in PARENT_FILES]
    batch = [jump.JumpActor.load(path, sha256(path)).weights / gain for path in parents]
    batch.extend(template(seed_rng, gain) for _ in range(36 if gain == 2. else 20))
    if previous:
        batch.extend(jump.JumpActor.load(path, sha256(path)).weights for path in sorted(previous.glob("*.npy")))
    run_one = partial(full_trial, seed=TRAIN, gain=gain)
    archive = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generations):
            rows = list(pool.map(run_one, batch))
            pairs = {f"{generation:03}-{i:03}": (w, r)
                     for i, (w, r) in enumerate(zip(batch, rows, strict=True))}
            archive.update(pairs)
            write_json(output / f"generation-{generation:03}.json", {key: row for key, (_, row) in pairs.items()})
            leaders = {obj: sorted(archive, key=lambda k: fitness(archive[k][1], obj), reverse=True)[:8]
                       for obj in OBJECTIVES}
            for objective, group in leaders.items():
                key = group[0]
                best, row = archive[key]
                np.save(output / f"{objective}.npy", best, allow_pickle=False)
                write_json(output / f"{objective}.json", dict(candidate=key, training=row))
            row = archive[leaders["balanced"][0]][1]
            print(f"{generation:03} {row['clearance_m']:.4f} m; drift={row['drift_m']:.4f} m; "
                  f"quiet={row['quiet_ticks']}, body={row['first_body_contact_step']}; "
                  f"flights={row['flights']}, step={row['corrective_step']}", flush=True)
            if not verdict(row, THRESHOLD):
                development = list(pool.map(partial(full_trial, seed=60251, gain=gain), [archive[leaders["balanced"][0]][0]]))
                if not verdict(development[0], THRESHOLD):
                    break
            batch = []
            for i in range(48):
                objective = OBJECTIVES[i % len(OBJECTIVES)]
                group = leaders[objective]
                weights, _ = archive[group[0 if i % 4 != 0 else rng.integers(len(group))]]
                scale = rng.choice([.006, .012, .025, .040, .072, .12, .22]) / (1. + .057 * generation)
                batch.append(vary(weights, rng, scale, (i // 3) % 3))
    for objective in OBJECTIVES:
        verify(output / f"{objective}.npy", output / f"review-{objective}.json", gain)


def verify(path, output, gain):
    digest = sha256(path)
    actor = jump.JumpActor.load(path, digest)
    takeoffs = [flight(actor.weights, seed, gain) for seed in HOLDOUT]
    rows = [full_trial(actor.weights, seed, gain) for seed in QUALIFICATION_SEEDS]
    reasons = [verdict(row, THRESHOLD) for row in rows]
    write_json(output, dict(model=digest, gain=gain, motion_veto=False, target_m=THRESHOLD,
        takeoff_passed=sum(row["confirmed"] and row["clearance_m"] >= THRESHOLD for row in takeoffs),
        takeoff_trials=takeoffs, full_passed=sum(not fail for fail in reasons),
        full_trials=rows, full_reasons=reasons))
    return output


def execute_and_power_down(path, qualified, output, *, acceptance=None, seed=62903, verified_replay=False):
    """Disable only the current simulated robot after an independently accepted replay."""
    import json
    from experiment import ResearchEnv
    if acceptance is None:
        acceptance = lambda row: verdict(row, THRESHOLD)
    proof = json.loads(qualified.read_bytes())
    recorded = next((row for row in proof["full_trials"] if row["seed"] == seed), None)
    checked = [recorded] if verified_replay and recorded is not None else proof["full_trials"]
    if (proof["target_m"] != THRESHOLD or proof["model"] != sha256(path)
            or proof.get("motion_veto") is not False
            or tuple(row["seed"] for row in proof["full_trials"]) != QUALIFICATION_SEEDS
            or any(acceptance(row) for row in checked)
            or (verified_replay and recorded is None)):
        raise ValueError("frozen experiment needs passing independent full trials")
    actor = jump.JumpActor.load(path, proof["model"])
    first_flight = flight(actor.weights, seed, proof["gain"])
    if not first_flight["confirmed"] or first_flight["clearance_m"] < THRESHOLD:
        raise ValueError("the execution seed must reproduce the independently measured upward launch")
    captured = []

    @contextmanager
    def capture(env):
        if not isinstance(env, ResearchEnv):
            raise ValueError("expected isolated simulated robot")
        captured.append(env)
        yield None

    row = full_trial(actor.weights, seed, proof["gain"], viewer=capture)
    failures = acceptance(row)
    if verified_replay and row != recorded:
        failures.append("重放未复现已核验结果")
    env = captured[-1]
    if not failures:
        env.submit(dict(action="emergency_stop", sequence_id=3))
    status = env.control_status()
    shutdown = not failures and not status["actuation_enabled"] and status["max_abs_actuator_torque_nm"] == 0.
    write_json(output, dict(model=proof["model"], simulation=True, target_m=THRESHOLD,
        shutdown_executed=shutdown, reasons=failures, replay=row, first_flight=first_flight,
        final_control=status))
    return shutdown


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, default=2.)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--generations", type=int, default=42)
    parser.add_argument("--previous", type=Path)
    search(**vars(parser.parse_args()))
