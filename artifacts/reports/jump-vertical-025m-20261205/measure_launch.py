"""Recheck the frozen candidates and summarize actual servo use before takeoff."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from search import HOLDOUT, TARGET_M, rollout
from core.guardian.safety import MAX_TARGET_SPEED
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.jump import JumpActor

DRIVE_JOINTS = ("hip_pitch", "knee", "ankle_pitch")
FRESH_SEEDS = (507107, 507197, 507217, 507241, 507259, 507281, 507301, 507359)


class LaunchTrace:
    def __init__(self):
        self.axes = None
        self.samples = []

    def __call__(self, env):
        if self.axes is None:
            all_axes = {limit.name: i for i, limit in enumerate(env.robot.limits)}
            self.axes = [all_axes[f"{side}_{joint}_joint"]
                         for side in ("left", "right") for joint in DRIVE_JOINTS]
            self.limits = [env.robot.limits[i] for i in self.axes]
            self.dt = env.model.opt.timestep
        sample = env.last_verified_sample
        self.samples.append((
            sample.step, env.data.ctrl[self.axes].copy(),
            env.data.actuator_force[self.axes].copy(),
            sample.foot_normal_force_n.left + sample.foot_normal_force_n.right,
        ))

    def summarize(self, flight, window_s=.20):
        takeoff = flight["takeoff_step"]
        if takeoff is None:
            return None
        lower = takeoff - math.ceil(window_s / self.dt)
        frames = [sample for sample in self.samples if lower - 1 <= sample[0] < takeoff]
        if len(frames) < 2:
            raise ValueError("need consecutive servo observations before takeoff")
        step, target, torque, foot_force = zip(*frames, strict=True)
        delta = np.diff(step)
        if not np.all(delta == 1):
            raise ValueError("servo observations are not consecutive")
        speed = np.abs(np.diff(target, axis=0)) / self.dt
        loaded = np.asarray(foot_force[1:]) > 0.05 * flight["mass_kg"] * 9.81
        if not loaded.any():
            raise ValueError("no loaded frames before takeoff")
        torques = np.asarray(torque)[1:][loaded]
        low, high = np.array([l.torque_nm for l in self.limits]).T
        utilization = np.maximum(torques / high, torques / low)
        return dict(
            first_step=step[1], last_step=step[-1], loaded_frames=int(loaded.sum()),
            peak_foot_force_n=float(max(foot_force)),
            joints={
                limit.name: dict(
                    peak_target_slew_rad_s=float(speed[loaded, i].max()),
                    slew_limit_fraction=float(np.mean(speed[loaded, i] >= MAX_TARGET_SPEED - 1e-7)),
                    peak_abs_measured_torque_nm=float(np.abs(torques[:, i]).max()),
                    peak_measured_torque_fraction=float(utilization[:, i].max()),
                )
                for i, limit in enumerate(self.limits)
            },
        )


def measure(path, seed):
    digest = sha256(path)
    actor = JumpActor.load(path, digest)
    trace = LaunchTrace()
    result = rollout(actor, seed, observer=trace)
    return dict(model=digest, flight=result, loaded_launch=trace.summarize(result))


def audit(search_directory, output, fresh_holdout=False):
    frozen = {}
    for objective in ("sole", "impulse", "grounded"):
        rows = json.loads((search_directory / f"holdout-{objective}.json").read_bytes())
        path = search_directory / f"{objective}.npy"
        check = measure(path, HOLDOUT[0])
        if check["model"] != rows["model"] or check["flight"] != rows["trials"][0]:
            raise ValueError(f"{objective} candidate did not reproduce its recorded holdout")
        if fresh_holdout:
            actor = JumpActor.load(path, check["model"])
            check["fresh_trials"] = [rollout(actor, seed) for seed in FRESH_SEEDS]
        frozen[objective] = check
    write_json(output, dict(
        target_minimum_sole_clearance_m=TARGET_M,
        ballistic_speed_for_25_cm_com_rise_m_s=math.sqrt(2 * 9.81 * TARGET_M),
        candidates=frozen,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("search_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fresh-holdout", action="store_true")
    audit(**vars(parser.parse_args()))
