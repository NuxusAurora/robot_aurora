"""Check recorded NB-01 episodes and print measured results as JSON."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.interfaces.robot_state import TelemetrySample


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory):
    run = json.loads((directory / "run.json").read_text())
    raw = (directory / "states.jsonl").read_bytes()
    samples = [TelemetrySample.model_validate_json(line) for line in raw.splitlines()]
    cfg, model = run["settings"], run["model"]
    check(run["status"] == "completed" and run["steps_completed"] == cfg["steps"], "incomplete run")
    check(not any(run["warning_counts"].values()) and run["control_targets_unchanged"], "physics checks")
    check(hashlib.sha256(raw).hexdigest() == run["states_sha256"], "telemetry checksum")
    steps = list(range(0, cfg["steps"] + 1, cfg["log_every"]))
    if steps[-1] != cfg["steps"]:
        steps.append(cfg["steps"])
    check([s.step for s in samples] == steps and len(samples) == run["samples"], "sample sequence")

    counts = Counter()
    first = {}
    for s in samples:
        state, forces = s.state, s.foot_normal_force_n
        check(state.episode_id == run["episode_id"] == directory.name, "episode id")
        check(math.isclose(state.timestamp, s.step * model["timestep_s"], abs_tol=1e-10), "sample time")
        check(len(state.joint_position) == len(state.joint_velocity) == model["nu"] == 29, "joint count")
        contacts = []
        for side in ("left", "right"):
            active = getattr(state.foot_contact, side)
            check(active == (getattr(forces, side) > model["foot_contact_threshold_n"]), "inconsistent contact")
            if active:
                first.setdefault(side, state.timestamp)
                contacts.append(side)
        counts["+".join(contacts) or "airborne"] += 1
    start, end = samples[0], samples[-1]
    data = {
        "episode_id": directory.name, "steps": steps[-1], "samples": len(samples),
        "simulation_s": end.state.timestamp, "stepping_wall_s": run["stepping_wall_s"],
        "initial_height_m": start.state.base_height, "final_height_m": end.state.base_height,
        "height_range_m": [min(s.state.base_height for s in samples), max(s.state.base_height for s in samples)],
        "contact_sample_counts": dict(counts), "first_contact_s": first,
        "initial_foot_force_n": start.foot_normal_force_n.model_dump(),
        "final_foot_force_n": end.foot_normal_force_n.model_dump(),
        "peak_foot_force_n": {k: max(getattr(s.foot_normal_force_n, k) for s in samples)
                              for k in ("left", "right")},
        "final_quaternion_wxyz": end.state.orientation,
        "max_abs_joint_change_rad": max(abs(q - q0) for s in samples
                                        for q, q0 in zip(s.state.joint_position, start.state.joint_position)),
        "all_warning_counts_zero": True, "states_sha256": run["states_sha256"],
    }
    if cfg["viewer"]:
        window = json.loads((directory / "viewer-window.json").read_text())
        png = (directory / "viewer.png").read_bytes()
        check(window["episode_id"] == directory.name and window["process_exit_code"] == 0, "viewer exit")
        check("IsViewable" in window["xwininfo"] and run["viewer_syncs"] > 1, "viewer visibility")
        check(hashlib.sha256(png).hexdigest() == window["png_sha256"], "screenshot checksum")
        data.update(viewer_syncs=run["viewer_syncs"], viewer_pixels=window["pixels"], viewer_exit=0)
    return data


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: audit_episodes.py VIEWER_EPISODE DROP_EPISODE")
    viewer, drop = [audit(Path(arg)) for arg in sys.argv[1:]]
    check(viewer.get("viewer_exit") == 0 and viewer["contact_sample_counts"].get("left+right"), "stand")
    check(drop["contact_sample_counts"].get("airborne") and drop["contact_sample_counts"].get("left+right")
          and drop["first_contact_s"]["left"] > 0 and drop["first_contact_s"]["right"] > 0, "landing")
    print(json.dumps({"viewer": viewer, "drop": drop}, indent=2, allow_nan=False))
