"""Training-only single-step demonstrations from IK, inverse dynamics and measured feedback."""
import mujoco
import numpy as np

from core.locomotion.protocol import AXES, SCALE, MotionCorrection
from core.locomotion.single_step import CLOCK_SIZE, DECISIONS
from evolution.experiments.gait_reference import GaitReference, smooth


class SingleStepReference(GaitReference):
    def __init__(self, lift_start=4.4, lift_rise=.75, preload=.005, sway=.12):
        super().__init__()
        self.lift_start, self.lift_rise = lift_start, lift_rise
        self.preload, self.lateral_shift = preload, sway

    def load_shift(self, time):
        return smooth((time - 1.8) / 2.8) * (1 - smooth((time - 7.8) / 2.8))

    def targets(self, time):
        pelvis = self.initial[:3].copy()
        feet = [origin.copy() for origin in self.origins]
        swing_x = smooth((time - 5.35) / 1.75)
        rise = smooth((time - self.lift_start) / self.lift_rise)
        lift = rise * (1 - smooth((time - 6.75) / 1.05))
        shift = self.lateral_shift * self.load_shift(time)
        pelvis[0] += .012 * swing_x + .028 * smooth((time - 7.8) / 2.8)
        pelvis[1] += shift
        pelvis[2] -= (.016 * smooth(time / 1.8) - .012 * smooth((time - 9.5) / 1.8)
                      + shift ** 2 / (2 * .64))
        feet[1][0] += .08 * swing_x
        feet[1][2] += .022 * lift - self.preload * smooth((time - 2.5) / 1.3) * (1 - rise)
        return pelvis, feet


def reference_frames(ref=None, *, decisions=DECISIONS, steady_entry=False):
    """Return bounded servo labels for the floating-base reference, never actuator commands."""
    if ref is None:
        ref = SingleStepReference()
    m, d = ref.model, ref.data
    period = .02
    times = np.arange(decisions + 1) * period
    poses, pelvis, coms, soles = [], [], [], []
    for t in times:
        ref.action(t)
        mujoco.mj_forward(m, d)
        p, feet = ref.targets(t)
        if any(np.linalg.norm(d.xpos[b] - target) > .002 for b, target in zip(ref.feet, feet)):
            raise ValueError(f'unreachable training reference at {t:.2f} s')
        poses.append(d.qpos.copy())
        pelvis.append(p)
        coms.append(d.subtree_com[0].copy())
        soles.append(np.array(feet)[:, :2])
    poses, pelvis, coms = map(np.asarray, (poses, pelvis, coms))
    velocities = np.zeros((len(times), m.nv))
    for i in range(1, len(times) - 1):
        mujoco.mj_differentiatePos(m, velocities[i], 2 * period, poses[i-1], poses[i+1])
    accels = np.gradient(velocities, period, axis=0)
    com_accels = np.gradient(np.gradient(coms, period, axis=0), period, axis=0)
    legs = ref.vindices
    actuators = [m.actuator(name).id for name in AXES]
    kp = m.actuator_gainprm[actuators, 0]
    kd = -m.actuator_biasprm[actuators, 2]
    actions = []
    for i, t in enumerate(times):
        d.qpos[:] = poses[i]
        d.qvel[:] = velocities[i]
        mujoco.mj_forward(m, d)
        effort = np.empty(m.nv)
        mujoco.mj_mulM(m, d, effort, accels[i])
        effort += d.qfrc_bias - d.qfrc_passive
        force = m.body_mass.sum() * (com_accels[i] - m.opt.gravity)
        center = coms[i, :2] - coms[i, 2] * force[:2] / force[2]
        left_share = .5 * (1 + ref.load_shift(t))
        shares = np.array([left_share, 1 - left_share])
        offset = center - shares @ soles[i]
        for body, share, sole in zip(ref.feet, shares, soles[i]):
            jac = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jac, None, np.r_[sole + offset, 0.], body)
            effort -= jac.T @ (share * force)
        posture = poses[i, ref.qindices] - ref.initial[ref.qindices]
        # Cyclic demonstrations start and finish at the same loaded posture.
        load_scale = 1. if steady_entry else smooth(t / .8)
        feedforward = load_scale * (effort[legs] + .8 * kd * velocities[i, legs]) / kp
        actions.append((posture + feedforward) / SCALE)
    actions = np.asarray(actions)
    if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1:
        frame, axis = np.unravel_index(np.argmax(np.abs(actions)), actions.shape)
        raise ValueError(f'single-step reference exceeds neural action bounds at {times[frame]:.2f} s: '
                         f'{AXES[axis]}={actions[frame, axis]:.3f}')
    return actions[:-1], pelvis[:-1, :2], np.diff(pelvis[:, :2], axis=0) / period


def desired_offsets(features, frames, reference):
    """Unclipped normalized labels for distillation, before the execution envelope."""
    actions, positions, velocities = reference
    x, y, roll, pitch, vx, vy, wx = features[:, CLOCK_SIZE:].T
    sagittal = np.clip(x - positions[frames, 0] + .25 * (vx - velocities[frames, 0]), -.12, .12)
    lateral = np.clip(-3 * (y - positions[frames, 1]) - .5 * (vy - velocities[frames, 1]), -.22, .22)
    roll_correction = np.clip(.5 * roll + .1 * wx, -.12, .12)
    pitch_correction = np.clip(.5 * pitch, -.12, .12)
    offsets = actions[frames] * SCALE
    for hip in (0, 6):
        offsets[:, hip] -= sagittal
        offsets[:, hip + 1] -= lateral
        offsets[:, hip + 4] += sagittal + pitch_correction
        offsets[:, hip + 5] += lateral + roll_correction
    return (offsets / SCALE).astype(np.float32)


def teacher_labels(features, frames, reference):
    return np.clip(desired_offsets(features, frames, reference), -1, 1)


class Demonstrator:
    def __init__(self, reference):
        self.reference = reference
        self.observations = []
        self.actions = []

    def predict(self, obs):
        frame = len(self.observations)
        action = teacher_labels(np.asarray([obs]), [frame], self.reference)[0]
        self.observations.append(obs)
        self.actions.append(action)
        return MotionCorrection.from_array(action)
