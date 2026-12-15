"""Offline demonstrations for a narrower 16 cm gait. The runtime only loads fitted weights."""
from dataclasses import dataclass

import numpy as np

from artifacts.reports.nb12.demonstrations.probe import DT, Ref
from core.locomotion.brisk_gait import valid_clock
from core.locomotion.level_gait import STRIDE_M
from core.locomotion.protocol import MotionCorrection, SCALE
from core.locomotion.single_step import CLOCK_SIZE
from evolution.experiments.gait_reference import smooth
from evolution.experiments.single_step_teacher import desired_offsets, reference_frames


@dataclass(frozen=True)
class Profile:
    step_frames: int = 70
    inward_m: float = .035
    sway_m: float = .117
    tau_s: float = .27
    crouch_m: float = .021
    lift_m: float = .020
    double_support: float = .28
    brake_s: float = .24
    pressure_roll: float = .7
    lateral_scale: float = 1.08
    terminal_bias_m: float = .004
    yaw_gain: float = .8
    yaw_damping_s: float = .05
    pitch_damping_s: float = .04
    roll_gain: float = 0.


class BriskTeacher:
    uses_angular_feedback = True

    def __init__(self, steps, first, profile):
        if steps not in (4, 6) or not valid_clock(profile.step_frames):
            raise ValueError('training uses four or six steps at a supported clock')
        self.step_frames = profile.step_frames
        self.profile = profile
        ref = Ref(steps, L=STRIDE_M, T=DT * self.step_frames, first=first,
                  sway=profile.sway_m, tau=profile.tau_s, crouch=profile.crouch_m,
                  ds=profile.double_support, lift=profile.lift_m, brake=profile.brake_s,
                  roll=profile.pressure_roll, comp=profile.lateral_scale)
        phase = (ref.times - ref.start) / ref.T
        ds = profile.double_support
        shift = np.zeros((len(phase), 2))
        for j in range(2):
            side = (int(first == 'right') + j) % 2
            # Each foot moves inwards only during its own first forward swing.
            shift[:, side] = (1 if side else -1) * profile.inward_m * smooth((phase-j-ds/2)/(1-ds))
        ref.f[:, :, 1] += shift
        pressure_shift = ref.shares * shift[:, 0] + (1-ref.shares) * shift[:, 1]
        width = round(7 * profile.tau_s / DT)
        kernel = np.exp(-np.abs(np.arange(-width, width+1)) * DT / profile.tau_s)
        pelvis_shift = np.convolve(np.pad(pressure_shift, width, mode='edge'), kernel/kernel.sum(), mode='valid')
        old_y = ref.p[:, 1].copy()
        ref.p[:, 1] += profile.lateral_scale * pelvis_shift
        ref.p[:, 2] += (old_y**2 - ref.p[:, 1]**2) / (2*.64)
        terminal = profile.terminal_bias_m * smooth((phase-(steps-1)-ds/2)/(1-ds))
        ref.f[:, (int(first == 'right')+steps-1) % 2, 0] += terminal
        ref.p[:, 0] += terminal/2
        actions, positions, velocities = reference_frames(ref, decisions=ref.N)
        # The policy observes Y relative to the midpoint of both feet, and world velocity.
        positions[:, 1] -= ref.f[:-1, :, 1].mean(axis=1)
        self.reference = actions, positions, velocities
        self.reset_x = float(ref.initial[0])
        self.states, self.actions, self.origins, self.heads, self.progress = [], [], [], [], []

    def labels(self, states, frames):
        features = np.zeros((len(frames), CLOCK_SIZE + 7))
        features[:, CLOCK_SIZE:] = states[:, :7]
        actions = desired_offsets(features, frames, self.reference).astype(np.float64)
        p = self.profile
        yaw_trim = np.clip(p.yaw_gain * states[:, 7] + p.yaw_damping_s * states[:, 9], -.08, .08)
        pitch_trim = np.clip(p.pitch_damping_s * states[:, 8], -.05, .05)
        roll_trim = np.clip(p.roll_gain * states[:, 2], -.05, .05)
        for hip in (0, 6):
            actions[:, hip+2] += yaw_trim / SCALE[hip+2]
            actions[:, hip+4] += pitch_trim / SCALE[hip+4]
            actions[:, hip+1] += roll_trim / SCALE[hip+1]
        return actions

    def predict(self, phase, frame, state):
        world = np.array([state])
        origin = phase.origin_m + self.reset_x
        world[0, 0] += origin
        action = self.labels(world, [len(self.actions)])[0].clip(-1, 1)
        self.states.append(state)
        self.actions.append(action)
        self.origins.append(origin)
        self.heads.append(phase.head)
        self.progress.append(frame / (phase.frames - 1))
        return MotionCorrection.from_array(action)

    def samples(self, seed):
        _, positions, velocities = self.reference
        frames = np.arange(len(positions))
        nominal = np.zeros((len(frames), 10))
        nominal[:, :2] = positions
        nominal[:, 4:6] = velocities
        noise = np.random.default_rng(seed).normal(size=nominal.shape)
        counter = nominal + noise * (.004,.006,.012,.012,.016,.018,.03,.012,.03,.03)
        labels = self.labels(nominal, frames)
        perturbed = self.labels(counter, frames)
        nominal[:, 0] -= self.origins
        counter[:, 0] -= self.origins
        return dict(head=np.asarray(self.heads), progress=np.asarray(self.progress), state=np.asarray(self.states),
                    action=np.asarray(self.actions), nominal=nominal, nominal_action=labels,
                    counter=counter, counter_action=perturbed)
