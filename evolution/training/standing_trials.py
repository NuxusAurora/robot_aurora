"""Held-out, paired trials for a frozen candidate and the zero-offset standing skill."""

import hashlib
import json
import multiprocessing
import statistics
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from core.cerebellum.policy import StandingActor
from core.cerebellum.protocol import POLICY_PERIOD, StandObservation
from evolution.training.standing_env import DIRECTIONS, NOISE_SD, TEST_PUSH_N, StandingEnv


@lru_cache(maxsize=1)
def _environment(scenario, horizon):
    return StandingEnv(horizon=horizon, scenario=scenario)


@lru_cache(maxsize=1)
def _actor(path):
    torch.set_num_threads(1)
    return StandingActor.load(path)


def paired_trial(task):
    path, scenario, horizon, seed = task
    actor, env = _actor(path), _environment(scenario, horizon)
    row = {"seed": seed, "scenario": scenario, "horizon_decisions": horizon}
    for arm in ("actor", "zero"):
        obs, initial = env.reset(seed=seed)
        if arm == "actor":
            row["initial"] = initial
        elif initial != row["initial"]:
            raise RuntimeError("paired initial conditions differ")
        done = False
        while not done:
            action = (actor.unit_action(StandObservation(values=tuple(obs.tolist())))
                      if arm == "actor" else np.zeros(4, dtype=np.float32))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        if truncated and (info["verified_ticks"] != horizon * POLICY_PERIOD or info["failure"] is not None):
            raise RuntimeError("incomplete trial reported as a successful time limit")
        row[arm] = info
    return row


def summarize(rows):
    result = {}
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        result[scenario] = {}
        batch = [r for r in rows if r["scenario"] == scenario]
        for arm in ("actor", "zero"):
            trials = [r[arm] for r in batch]
            recovered = [x["recovery_s"] for x in trials if x["recovery_s"] is not None]
            result[scenario][arm] = {
                "trials": len(trials), "completed": sum(x["failure"] is None for x in trials),
                "guardian_stops": sum(str(x["failure"]).startswith("guardian:") for x in trials),
                "falls": sum(x["failure"] == "fall" for x in trials),
                "mean_rms_tilt_rad": statistics.mean(x["rms_tilt_rad"] for x in trials),
                "mean_peak_push_tilt_rad": statistics.mean(x["peak_push_tilt_rad"] for x in trials),
                "max_tilt_rad": max(x["peak_tilt_rad"] for x in trials),
                "min_height_m": min(x["min_height_m"] for x in trials),
                "max_abs_offset_rad": max(x["max_abs_offset_rad"] for x in trials),
                "recovered": len(recovered), "median_recovery_s": statistics.median(recovered) if recovered else None,
            }
    return result


def evaluate(actor_path: Path, root: Path, static_trials: int, dynamic_seeds: int, workers: int,
             seed_base: int = 10_000) -> Path:
    if min(static_trials, dynamic_seeds, workers) < 1:
        raise ValueError("trial counts and workers must be positive")
    actor_path = actor_path.resolve()
    digest = hashlib.sha256(actor_path.read_bytes()).hexdigest()
    tasks = [(actor_path, "static", 1500, seed_base+i) for i in range(static_trials)]
    tasks += [(actor_path, scenario, 200, seed_base+10_000+i) for scenario in (*DIRECTIONS, "random")
              for i in range(dynamic_seeds)]
    run = root / (datetime.now(timezone.utc).strftime("trials-%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    print(f"Paired evaluation in {run}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        with (run / "trials.jsonl").open("x", buffering=1) as log:
            for index, row in enumerate(pool.map(paired_trial, tasks), 1):
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                if index % 10 == 0 or index == len(tasks):
                    print(f"{index}/{len(tasks)} pairs recorded", flush=True)
    if hashlib.sha256(actor_path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("candidate changed during evaluation")
    groups = summarize(rows)
    result = {"schema": "nb03-paired-trials-v1", "actor_sha256": digest, "seed_base": seed_base,
              "trials_sha256": hashlib.sha256((run / "trials.jsonl").read_bytes()).hexdigest(),
              "static_duration_s": 30., "dynamic_duration_s": 4., "push_force_n": TEST_PUSH_N,
              "observation_noise_sd": NOISE_SD, "groups": groups}
    static = groups["static"]["actor"]
    result["meets_static_reference"] = (static["completed"] >= .95 * static_trials and static["guardian_stops"] == 0
                                        if static_trials >= 100 else None)
    (run / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return run
