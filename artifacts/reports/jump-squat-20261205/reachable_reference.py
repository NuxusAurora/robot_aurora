"""Refit a training reference near the servo targets reached during a guarded rollout."""
import numpy as np

from squat_metrics import STAND_TICKS, rollout
from simulation.jump import PhaseJumpActor
from core.locomotion.protocol import SCALE


def refit(weights, seed, margin=.009):
    """Remove surplus requested travel only in observed decision intervals.

    The unchanged limiter makes many far-ahead requests equivalent. Bringing
    those requests close to the reachable path makes small weight mutations
    affect executed movement. Verification still uses an ordinary frozen actor.
    """
    if margin < .002:
        raise ValueError('margin must cover a target update')
    policy = PhaseJumpActor(weights)
    centers = policy.CENTERS
    basis = np.exp(-.5 * ((centers[:, None]-centers[None,:])/.0065)**2)
    basis /= basis.sum(axis=1, keepdims=True)
    projected = basis @ weights[:, :len(centers)].T
    scales = SCALE[[0,3,4]]
    samples, starts = [], {}
    axes = neutral = None

    def collect(env):
        nonlocal axes, neutral
        tick = env.steps - STAND_TICKS
        if tick < 0:
            return
        if axes is None:
            names = [j.name for j in env.robot.limits]
            axes = [names.index(n) for n in ('left_hip_pitch_joint','left_knee_joint','left_ankle_pitch_joint')]
            neutral = env.model.key_ctrl[env.robot.stand_key, axes]
        samples.append((env.data.ctrl[axes]-neutral).copy())
        if tick % 10 == 0 and tick//10 < len(centers):
            k = tick//10
            feedback = weights[:, len(centers):] @ policy.features(centers[k],env.last_verified_sample.state)[-4:]
            starts[k] = (feedback, np.clip(projected[k]+feedback,-1.,1.)*scales)

    rollout(policy, seed, collect)
    path = np.asarray(samples)
    for k, (feedback, desired) in starts.items():
        segment = path[k*10:k*10+11]
        if len(segment) != 11:
            continue
        nearby = np.clip(desired, segment.min(axis=0)-margin, segment.max(axis=0)+margin)
        projected[k] = nearby/scales - feedback
    result = weights.copy()
    result[:, :len(centers)] = np.linalg.solve(basis, projected).T
    return result
