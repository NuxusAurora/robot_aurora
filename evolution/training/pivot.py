"""Fit a turning cerebellum to offline floating-base IK and inverse-dynamics demonstrations."""
import math

import numpy as np
import torch

from core.locomotion.pivot import FRAMES, HALF_FRAMES, MAX_INCREMENT_DEG, PivotActor
from core.locomotion.protocol import SCALE
from evolution.experiments.gait_reference import GaitReference, smooth
from evolution.experiments.single_step_teacher import reference_frames


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


class PivotReference(GaitReference):
    def __init__(self, degrees, sway):
        super().__init__()
        self.angle = math.radians(degrees)
        self.sway = sway
        self.center = np.mean(self.origins, axis=0)

    @staticmethod
    def phase(time):
        half = HALF_FRAMES * .02
        second = time >= half
        return second, 12 * (time - (half if second else 0.)) / half

    def foot_angles(self, time):
        second, t = self.phase(time)
        advance = self.angle * smooth((t - 5.35) / 1.65)
        return (advance, self.angle) if second else (0., advance)

    def load_shift(self, time):
        second, t = self.phase(time)
        return (-1 if second else 1) * smooth((t - 1.8) / 2.8) * (1 - smooth((t - 7.8) / 2.8))

    def orientations(self, time):
        angles = self.foot_angles(time)
        yaw = sum(angles) / 2
        return (math.cos(yaw/2), 0., 0., math.sin(yaw/2)), [rotation(a) @ r for a, r in zip(angles, self.rotations)]

    def targets(self, time):
        second, t = self.phase(time)
        angles = self.foot_angles(time)
        feet = [self.center + rotation(a) @ (p-self.center) for p, a in zip(self.origins, angles)]
        center = np.mean(feet, axis=0)
        support = feet[int(second)]
        load = self.load_shift(time)
        toward = support[:2] - center[:2]
        p = self.initial[:3].copy()
        p[:2] += center[:2] - self.center[:2] + abs(load) * self.sway * toward/np.linalg.norm(toward)
        p[2] -= .004 + .012*(smooth(t/1.8) - smooth((t-9.5)/1.8)) + (load*self.sway)**2/(2*.64)
        rise = smooth((t-4.4)/.75)
        feet[int(not second)][2] += .024*rise*(1-smooth((t-6.75)/1.05)) - .005*smooth((t-2.5)/1.3)*(1-rise)
        return p, feet


def examples(degrees, sway, yaw_gain, yaw_damping):
    ref = PivotReference(degrees, sway)
    action, pos, vel = reference_frames(ref, decisions=FRAMES, steady_entry=True)
    yaw = np.array([sum(ref.foot_angles(i*.02))/2 for i in range(FRAMES)])
    c, s = np.cos(yaw), np.sin(yaw)
    nominal = np.zeros((FRAMES, 9))
    for i, values in ((0, pos - ref.center[:2]), (4, vel)):
        nominal[:, i] = c*values[:, 0] + s*values[:, 1]
        nominal[:, i+1] = -s*values[:, 0] + c*values[:, 1]
    nominal[:, 7] = yaw
    nominal[:, 8] = np.gradient(yaw, .02)
    rng = np.random.default_rng(91576)
    delta = rng.normal(size=nominal.shape) * (.005,.007,.015,.015,.02,.025,.025,.018,.04)
    x, y, roll, pitch, vx, vy, wx, yaw_error, wz = delta.T
    sagittal = x + .25*vx
    lateral = -3*y - .5*vy
    trim = np.zeros_like(action)
    for hip in (0, 6):
        trim[:, hip] -= sagittal
        trim[:, hip+1] -= lateral
        trim[:, hip+2] += yaw_gain*yaw_error + yaw_damping*wz
        trim[:, hip+4] += sagittal + .5*pitch
        trim[:, hip+5] += lateral + .5*roll + .1*wx
    return nominal, action, delta, trim/SCALE


def train_pivot(path, *, sway=.12, yaw_gain=.65, yaw_damping=.012):
    torch.set_num_threads(1)
    actor = PivotActor()
    fractions = np.linspace(0., 1., 5)
    rows = [examples(f*MAX_INCREMENT_DEG, sway, yaw_gain, yaw_damping) for f in fractions]
    units = actor.units.numpy()
    feedback = np.linalg.lstsq(np.concatenate([r[2] for r in rows])/units,
                               np.concatenate([r[3] for r in rows]), rcond=None)[0]
    residual = np.stack([action - (state/units) @ feedback for state, action, *_ in rows])
    context = np.column_stack((np.ones_like(fractions), fractions, fractions**2))
    targets = np.linalg.lstsq(context, residual.reshape(len(rows), -1), rcond=None)[0]
    clock = torch.arange(FRAMES, dtype=torch.float64)[:, None] / FRAMES
    basis = actor.basis(clock).numpy()
    weights = np.linalg.lstsq(basis, targets.reshape(3, FRAMES, 12).transpose(1,0,2).reshape(FRAMES,36), rcond=None)[0]
    with torch.no_grad():
        actor.phase.weight.copy_(torch.from_numpy(weights.reshape(-1,3,12).transpose(1,0,2).reshape(-1,12).T))
        actor.feedback.weight.copy_(torch.from_numpy(feedback.T))
        errors = []
        for f, (state, action, *_rest) in zip(fractions, rows):
            fit = actor(clock.float(), torch.full((FRAMES, 1), float(f)), torch.tensor(state, dtype=torch.float32))
            errors.append(float(np.mean((fit.numpy()-action)**2)))
    actor.save(path)
    return dict(method='supervised RBF policy fitted to pivot demonstrations and perturbed body feedback, mirrored for right turns',
                samples=len(rows)*FRAMES*2, increments_deg=(fractions*MAX_INCREMENT_DEG).tolist(),
                sway_m=sway, yaw_gain=yaw_gain, yaw_damping_s=yaw_damping, mse=errors)


def train_turn_walk(directory, stride, registry, workers, profile):
    from shutil import copyfile

    from core.locomotion.footsteps import SIDES
    from core.memory.footstep_registry import FootstepRegistry
    from core.memory.missions import write_json
    from core.memory.registry import sha256
    from evolution.training.footsteps import train_pair

    directory.mkdir(parents=True, exist_ok=False)
    feet = FootstepRegistry(registry)
    source = None
    with feet.pinned('standard', stride, exact=True, optional=True) as accepted:
        if accepted:
            release, actors = accepted
            for side in SIDES:
                actors[side].save(directory/f'{side}.pt')
            source = dict(model=release['model'], evaluation=release['evaluation'])
    if source is None:
        generated = directory/'forward'
        train_pair(generated, stride, workers=workers)
        for side in SIDES:
            copyfile(generated/f'{side}.pt', directory/f'{side}.pt')
        source = dict(training='forward/training.json', sha256=sha256(generated/'training.json'))
    sway, gain, damping = profile
    fit = train_pivot(directory/'pivot.pt', sway=sway, yaw_gain=gain, yaw_damping=damping)
    write_json(directory/'training.json', dict(pivot=fit, forward=source, stride_m=stride,
               sha256={s: sha256(directory/f'{s}.pt') for s in ('pivot', *SIDES)}))
