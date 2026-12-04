"""Verify a recorded NB-03 evaluation against the frozen weights and per-seed results."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.cerebellum.protocol import OFFSET_LIMIT_RAD, POLICY_PERIOD
from evolution.training.standing_env import DIRECTIONS
from evolution.training.standing_trials import summarize


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(candidate: Path, trials: Path) -> int:
    training = json.loads((candidate / "training.json").read_text())
    report = json.loads((trials / "summary.json").read_text())
    for name in ("actor.pt", "ppo.zip"):
        digest = hashlib.sha256((candidate / name).read_bytes()).hexdigest()
        check(training["sha256"][name] == digest, f"training checksum for {name}")
    check(report["actor_sha256"] == training["sha256"]["actor.pt"], "evaluated actor checksum")
    raw = (trials / "trials.jsonl").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == report["trials_sha256"], "trial checksum")
    rows = [json.loads(line) for line in raw.splitlines()]
    base = report.get("seed_base", 10_000)
    expected = {(scenario, base + (0 if scenario == "static" else 10_000) + n)
                for scenario in ("static", *DIRECTIONS, "random")
                for n in range(report["groups"][scenario]["actor"]["trials"])}
    check(len(rows) == len(expected) and {(r["scenario"], r["seed"]) for r in rows} == expected,
          "missing, unexpected or duplicate trial")
    for r in rows:
        horizon = 1500 if r["scenario"] == "static" else 200
        check(r["horizon_decisions"] == horizon, "trial duration")
        for arm in ("actor", "zero"):
            m = r[arm]
            check(all(math.isfinite(x) for x in m.values() if isinstance(x, float)), "nonfinite result")
            check(0. <= m["max_abs_offset_rad"] <= (OFFSET_LIMIT_RAD if arm == "actor" else 0.),
                  "offset boundary")
            check(0 <= m["verified_ticks"] <= m["physics_steps"] <= horizon * POLICY_PERIOD, "tick counts")
            if m["failure"] is None:
                check(m["verified_ticks"] == horizon * POLICY_PERIOD and m["decisions"] == horizon,
                      "successful run ended early")
                check(m["peak_tilt_rad"] <= math.radians(15.) and m["min_height_m"] >= .70, "fall criterion")
            else:
                check(m["failure"] == "fall" or m["failure"].startswith("guardian:"), "unclassified failure")
    groups = summarize(rows)
    check(groups == report["groups"], "summary differs from individual seeds")
    static = groups["static"]["actor"]
    reference = (static["completed"]/static["trials"] >= .95 and static["guardian_stops"] == 0
                 if static["trials"] >= 100 else None)
    check(report["meets_static_reference"] == reference, "static verdict")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    print(f"{audit(args.candidate, args.trials)} paired trials verified")
