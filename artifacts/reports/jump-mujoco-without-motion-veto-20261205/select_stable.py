"""Select a frozen jump with a verified standing recovery before a simulated power-off."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from experiment import ARTIFACTS, PARENT_FILES, THRESHOLD, full_trial, jump, sha256, template, write_json
from landing import OBJECTIVES, fitness, vary, verify

GAIN = 2.
DEVELOPMENT = (60251, 60887, 60337)
MINIMUM_QUIET = 500


def recovered_stand(row):
    """Verify the requested height and standing recovery for this isolated run."""
    checks = (
        (row["initial_quiet_ticks"] >= 50, "起跳前未站稳"),
        (row["flight_ticks"] >= 10 and row["clearance_m"] >= THRESHOLD, "有效足底离地未达到 25 厘米"),
        (row["first_body_contact_step"] is None, "身体其他部位触地"),
        (row["quiet_ticks"] >= MINIMUM_QUIET, "末段双脚连续站稳不足 1 秒"),
        (row["steps"] == 2250 and not (row["safety_trip"] or row["interrupted"]), "仿真未完整结束"),
    )
    return [reason for passed, reason in checks if not passed]


def recover_candidates(directory, expanded):
    """Reconstruct deterministic candidate weights from the saved per-round scores."""
    rng = np.random.default_rng(332201)
    seed_rng = np.random.default_rng(802231)
    parents = [ARTIFACTS / name for name in PARENT_FILES]
    batch = [jump.JumpActor.load(path, sha256(path)).weights / GAIN for path in parents]
    batch.extend(template(seed_rng, GAIN) for _ in range(36))
    batch.extend(jump.JumpActor.load(path, sha256(path)).weights for path in sorted(expanded.glob("*.npy")))
    archive = {}
    for gen, path in enumerate(sorted(directory.glob("generation-*.json"))):
        rows = json.loads(path.read_bytes())
        assert len(rows) == len(batch), f"{path}: wrong batch size"
        archive.update({key: (weights, row) for (key, row), weights in zip(rows.items(), batch, strict=True)})
        leaders = {obj: sorted(archive, key=lambda k: fitness(archive[k][1], obj), reverse=True)[:8]
                   for obj in OBJECTIVES}
        batch = []
        for i in range(48):
            group = leaders[OBJECTIVES[i % len(OBJECTIVES)]]
            weights, _ = archive[group[0 if i % 4 != 0 else rng.integers(len(group))]]
            scale = rng.choice([.006, .012, .025, .040, .072, .12, .22]) / (1. + .057 * gen)
            batch.append(vary(weights, rng, scale, (i // 3) % 3))
    for objective, group in leaders.items():
        expected = jump.JumpActor.load(directory / f"{objective}.npy",
                                      sha256(directory / f"{objective}.npy")).weights
        np.testing.assert_array_equal(archive[group[0]][0], expected)
    return archive


def evaluate(item):
    key, weights, training = item
    rows = [training]
    for seed in DEVELOPMENT:
        rows.append(full_trial(weights, seed, GAIN))
        if recovered_stand(rows[-1]):
            break
    return key, rows


def select(directory, expanded, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    archive = recover_candidates(directory, expanded)
    candidates = [(key, weights, row) for key, (weights, row) in archive.items() if not recovered_stand(row)]
    items = sorted(candidates, key=lambda item: (item[2]["flights"], item[2]["drift_m"], -item[2]["quiet_ticks"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(evaluate, items))
    write_json(output / "development.json", results)
    successes = [(key, rows) for key, rows in results.items()
                 if len(rows) == 1 + len(DEVELOPMENT) and all(not recovered_stand(row) for row in rows)]
    successes.sort(key=lambda item: (max(r["flights"] for r in item[1]), max(r["drift_m"] for r in item[1])))
    print(f"{len(successes)}/{len(candidates)} with stable recovery", flush=True)
    for i, (key, rows) in enumerate(successes[:5], start=1):
        path = output / f"actor-{i}.npy"
        np.save(path, archive[key][0], allow_pickle=False)
        report = output / f"decision-{i}.json"
        verify(path, report, GAIN)
        proof = json.loads(report.read_bytes())
        proof["search_candidate"] = key
        proof["recovered_stand_passed"] = sum(not recovered_stand(row) for row in proof["full_trials"])
        proof["recovered_stand_failures"] = [recovered_stand(row) for row in proof["full_trials"]]
        write_json(report, proof)
        print(i, key, proof["recovered_stand_passed"], flush=True)
        if proof["takeoff_passed"] == len(proof["takeoff_trials"]) and proof["recovered_stand_passed"] == len(proof["full_trials"]):
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("expanded", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    select(**vars(parser.parse_args()))
