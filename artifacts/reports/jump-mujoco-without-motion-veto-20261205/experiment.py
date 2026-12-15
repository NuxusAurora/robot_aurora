"""Local MuJoCo jump experiment with the Guardian motion veto removed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts/reports"
sys.path[:0] = [str(ROOT), str(ARTIFACTS / "jump-takeoff-only-20261205")]

import evaluate as takeoff
import simulation.jump as jump
from core.evaluator.jump import QUALIFICATION_SEEDS, qualify, verdict
from core.guardian.safety import Guardian
from core.locomotion.protocol import MotionCorrection, SCALE
from core.locomotion.spinal import MotionSpinalCord
from core.memory.missions import write_json
from core.memory.registry import sha256
from simulation.motion_env import MotionEnv

THRESHOLD = .25
TRAIN = 60173
HOLDOUT = (61967, 61979, 61981, 61987, 61991, 62003, 62011, 62017)
GRID = jump.PhaseJumpActor.CENTERS * 2.
AXIS_SCALE = SCALE[[0, 3, 4]]
PARENT_FILES = (
    "jump-vertical-025m-20261205/refinement/sole.npy",
    "jump-vertical-025m-20261205/refinement/impulse.npy",
    "jump-squat-20261205/height/technique.npy",
    "jump-resume-20261205T1128Z/candidate-3/actor.npy",
)


class ClockOnlyGuardian(Guardian):
    """Keep the inherited watchdog and explicit stop latch for this process."""
    def check_feedback(self, state, torque_nm):
        pass

    def authorize(self, step, state, torque_nm, previous, targets):
        self.check_clock(step)


class ResearchSpinalCord(MotionSpinalCord):
    """Apply validated neural offsets directly within the modeled joint range."""
    def __init__(self, stand_targets, joint_names, limits, gain):
        super().__init__(stand_targets, joint_names, limits)
        self.gain = gain

    def propose_jump(self, previous, timestep, correction, state):
        offsets = MotionCorrection.model_validate(correction).offsets() * self.gain
        desired = list(self._stand_targets)
        for axis, offset in zip(self.motion_axes, offsets, strict=True):
            limit = self.limits[axis]
            lo, hi = limit.target_rad
            if limit.name.endswith("knee_joint"):
                lo = max(0., lo)
            desired[axis] = float(np.clip(desired[axis] + offset, lo, hi))
        return tuple(desired)


class ResearchEnv(MotionEnv):
    def __init__(self, episode_id, *, pitch_rad=0., gain=1.):
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("expected a finite positive correction gain")
        self.gain = gain
        super().__init__(episode_id, pitch_rad=pitch_rad)

    def reset(self, lift_m=0., *, roll_rad=0., pitch_rad=0.):
        if lift_m != 0.:
            raise ValueError("jump must start on the floor")
        super().reset(roll_rad=roll_rad, pitch_rad=pitch_rad)
        self.guardian = ClockOnlyGuardian(self.robot.limits, self._timestep)
        names = tuple(joint["name"] for joint in self.robot.joints)
        self.spinal = ResearchSpinalCord(self._applied, names, self.robot.limits, self.gain)


def flight(weights, seed, gain):
    with patch.object(takeoff, "MotionEnv", partial(ResearchEnv, gain=gain)):
        return takeoff.rollout(jump.PhaseJumpActor(weights), seed)


def full_trial(weights, seed, gain, viewer=False):
    with patch.object(jump, "MotionEnv", partial(ResearchEnv, gain=gain)):
        return jump.trial(jump.PhaseJumpActor(weights), seed, viewer=viewer)


def template(rng, gain):
    """Fit a neural phase reference with support, release, tuck and landing."""
    bottom = rng.uniform(.44, .77)
    push = rng.uniform(.075, .23)
    tuck_delay = rng.uniform(.017, .15)
    tucked = bottom + push + tuck_delay
    descend = tucked + rng.uniform(.09, .20)
    touchdown = descend + rng.uniform(.11, .25)
    knee = rng.uniform(.56, 1.58)
    squat = np.array([-knee * rng.uniform(.42, .62), knee, -knee * rng.uniform(.32, .51)])
    extension = np.array([rng.uniform(-.20, .25), rng.uniform(0., .15), rng.uniform(.25, .85)])
    tuck_knee = rng.uniform(.48, 1.65)
    tuck = np.array([-tuck_knee * rng.uniform(.35, .78), tuck_knee, rng.uniform(-.58, .28)])
    land_knee = rng.uniform(.13, 1.00)
    landing = np.array([-land_knee * rng.uniform(.35, .68), land_knee, -land_knee * rng.uniform(.21, .62)])
    weights = np.zeros(jump.PhaseJumpActor.SHAPE)
    for axis in range(3):
        extension_start = bottom + rng.uniform(-.045, .045)
        turn = extension_start + push * rng.uniform(.64, 1.16)
        fly = max(turn + .019, tucked + rng.uniform(-.07, .07))
        settle = max(fly + .032, descend)
        end = max(settle + .04, touchdown)
        times = [0., max(.03, extension_start - .34), extension_start, turn, fly, settle, end, end + .34, 1.99]
        poses = [0., 0., squat[axis], extension[axis], tuck[axis], tuck[axis], landing[axis], 0., 0.]
        weights[axis, :len(GRID)] = np.interp(GRID, times, poses) / (AXIS_SCALE[axis] * gain)
    return weights


def mutation(weights, event, rng, size, focus):
    center = ((event or 680) - takeoff.STAND_TICKS) * .002
    if focus:
        knots = center + np.linspace(-.24, .29, 7) + rng.uniform(-.04, .04, 7)
    else:
        knots = rng.uniform(.10, 1.40, 7)
    width = rng.uniform(.025, .12)
    kernel = np.exp(-.5 * ((GRID[None, :] - knots[:, None]) / width) ** 2)
    probe = weights.copy()
    probe[:, :len(GRID)] += size * (rng.normal(size=(3, len(knots))) @ kernel)
    probe[:, len(GRID):] += size * .15 * rng.normal(size=(3, 4))
    return probe


def score(row, objective):
    if row["confirmed"]:
        if objective == "height":
            return 1, row["clearance_m"], row["com_rise_m"]
        return 1, row["com_rise_m"], row["clearance_m"]
    return 0, row["max_ground_upward_m_s"], 0.


def search(output, gain, generations, population, workers, random_seed):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(random_seed)
    parents = [ARTIFACTS / name for name in PARENT_FILES]
    batch = [jump.JumpActor.load(path, sha256(path)).weights / gain for path in parents]
    batch.extend(template(rng, gain) for _ in range(population - len(batch)))
    archive = {}
    objectives = ("height", "impulse")
    write_json(output / "settings.json", dict(
        gain=gain, motion_veto=False, train_seed=TRAIN, random_seed=random_seed,
        target_m=THRESHOLD, generations=generations, population=population,
        parents={str(p.relative_to(ROOT)): sha256(p) for p in parents},
    ))
    evaluator = partial(flight, seed=TRAIN, gain=gain)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generations):
            rows = list(pool.map(evaluator, batch))
            entries = {f"{generation:03}-{i:03}": (w, row) for i, (w, row) in enumerate(zip(batch, rows, strict=True))}
            archive.update(entries)
            write_json(output / f"generation-{generation:03}.json", {key: row for key, (_, row) in entries.items()})
            leaders = {o: sorted(archive, key=lambda k: score(archive[k][1], o), reverse=True)[:10] for o in objectives}
            best = archive[leaders["height"][0]][1]
            strongest = archive[leaders["impulse"][0]][1]
            print(f"{generation:03} sole={best['clearance_m']:.4f} m COM rise={strongest['com_rise_m']:.4f} m", flush=True)
            if generation == generations - 1 or best["clearance_m"] >= THRESHOLD:
                break
            batch = []
            for i in range(population):
                if i % 9 == 0:
                    batch.append(template(rng, gain))
                    continue
                group = leaders[objectives[(i // 2) % len(objectives)]]
                weights, row = archive[group[0 if i % 3 else rng.integers(len(group))]]
                scale = rng.choice([.025, .06, .11, .20, .38]) / (1. + .04 * generation)
                batch.append(mutation(weights, row["takeoff_step"], rng, scale, i % 2))
        for objective in objectives:
            key = leaders[objective][0]
            weights, training = archive[key]
            path = output / f"{objective}.npy"
            np.save(path, weights, allow_pickle=False)
            write_json(output / f"{objective}.json", dict(candidate=key, training=training, sha256=sha256(path)))
            rows = [flight(weights, seed, gain) for seed in HOLDOUT]
            full = [full_trial(weights, seed, gain) for seed in QUALIFICATION_SEEDS]
            reasons = [verdict(row, THRESHOLD) for row in full]
            write_json(output / f"independent-{objective}.json", dict(
                model=sha256(path), gain=gain, motion_veto=False, target_m=THRESHOLD,
                takeoff_passed=sum(r["confirmed"] and r["clearance_m"] >= THRESHOLD for r in rows),
                takeoff_trials=rows, full_passed=sum(not failures for failures in reasons),
                full_trials=full, full_reasons=reasons,
            ))
            qualify(path, sha256(path), output / f"standard-{objective}", THRESHOLD)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", type=float, required=True)
    parser.add_argument("--generations", type=int, default=26)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=802231)
    search(**vars(parser.parse_args()))
