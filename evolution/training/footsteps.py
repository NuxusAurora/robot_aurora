"""Train reusable foot policies from floating-base physics references and perturbed sensory examples."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from core.locomotion.footsteps import DECISIONS, SIDES, FootActor
from core.locomotion.single_step import CLOCK_SIZE
from core.memory.missions import write_json
from core.memory.registry import sha256
from evolution.experiments.gait_reference import smooth
from evolution.experiments.single_step_teacher import SingleStepReference, desired_offsets, reference_frames


class FootReference(SingleStepReference):
    def __init__(self, side, stride, gap, rise, sway, extra_lift=.0, transfer=.85, landing_bias=.0):
        super().__init__(sway=sway)
        self.swing = SIDES.index(side)
        self.direction = 1 if side == 'right' else -1
        self.stride, self.gap, self.rise = stride, gap, rise
        self.extra_lift, self.transfer, self.landing_bias = extra_lift, transfer, landing_bias

    def load_shift(self, time):
        return self.direction * super().load_shift(time)

    def targets(self, time):
        p, feet = super().targets(time)
        # Work in the horizontal midpoint frame of the two feet at primitive entry.
        # The new foot lands stride metres ahead of the *actual* supporting foot.
        travel = self.stride + self.gap + self.landing_bias
        swing = smooth((time - 5.35)/1.75)
        p[0] = self.initial[0] + travel * (.15*swing + .35*smooth((time-7.8)/2.8))
        # Move over the loaded sole before lifting a foot from a staggered stance.
        p[0] += self.transfer * self.gap * smooth((time-1.)/2.8) * (1-smooth((time-7.8)/2.8))
        p[2] -= .004 * min(1., abs(self.gap)/.035) * (1-smooth(time/1.8))
        lift = feet[1][2] - self.origins[1][2]
        lift += self.extra_lift * min(1., max(0., self.gap/self.stride)) * smooth(
            (time-self.lift_start)/self.lift_rise) * (1-smooth((time-6.75)/1.05))
        feet = [origin.copy() for origin in self.origins]
        feet[self.swing][0] += -.5*self.gap + travel*swing
        feet[1-self.swing][0] += .5*self.gap
        feet[self.swing][2] += lift + self.rise*swing
        p[2] += .5*self.rise*smooth((time-7.8)/2.8)
        return p, feet


def examples(case, side, stride, sway, extra_lift, transfer, landing_bias, damping):
    gap_ratio, terrain_ratio = case
    ref = reference_frames(FootReference(side, stride, gap_ratio*stride, terrain_ratio*.003,
                                         sway, extra_lift, transfer, landing_bias))
    obs = np.zeros((DECISIONS, CLOCK_SIZE+7))
    obs[:, CLOCK_SIZE:CLOCK_SIZE+2] = ref[1]
    obs[:, CLOCK_SIZE+4:CLOCK_SIZE+6] = ref[2]
    frame = np.arange(DECISIONS)
    labels = desired_offsets(obs, frame, ref)
    rng = np.random.default_rng(419 + SIDES.index(side))
    perturbed = obs.copy()
    perturbed[:, CLOCK_SIZE:] += rng.normal(size=(DECISIONS, 7)) * (.005,.007,.015,.015,.02,.025,.025)
    perturbation = perturbed - obs
    # Counterfactual examples teach stronger corrective responses to lateral velocity and roll rate.
    teacher_input = perturbed.copy()
    teacher_input[:, CLOCK_SIZE+5] += (damping[0]-1) * perturbation[:, CLOCK_SIZE+5]
    teacher_input[:, CLOCK_SIZE+6] += (damping[1]-1) * perturbation[:, CLOCK_SIZE+6]
    return (gap_ratio, terrain_ratio, obs[:, CLOCK_SIZE:], labels,
            perturbation[:, CLOCK_SIZE:], desired_offsets(teacher_input, frame, ref)-labels)


def train_pair(directory: Path, stride_m, *, sway=.12, extra_lift=.0, transfer=.85,
               landing_bias=.0, damping=(1.,1.), workers=4):
    if not (1 <= workers <= 8 and .055 <= stride_m <= .11 and .10 <= sway <= .13
            and 0 <= extra_lift <= .01 and 0 <= transfer <= 1.1 and abs(landing_bias) <= .005
            and len(damping) == 2 and all(.5 <= gain <= 5 for gain in damping)):
        raise ValueError('invalid primitive training configuration')
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    contexts = [(g, h) for g in (0., .5, 1.) for h in (-1., 0., 1.)]
    curves = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for side in SIDES:
            make_row = partial(examples, side=side, stride=stride_m, sway=sway, extra_lift=extra_lift,
                               transfer=transfer, landing_bias=landing_bias, damping=damping)
            rows = list(pool.map(make_row, contexts))
            actor = FootActor(side, stride_m)
            units = actor.units.numpy()
            dx, dy = np.concatenate([r[4] for r in rows])/units, np.concatenate([r[5] for r in rows])
            feedback = np.linalg.lstsq(dx, dy, rcond=None)[0]
            clock = torch.arange(DECISIONS, dtype=torch.float64)[:, None] / DECISIONS
            basis = actor.basis(clock).numpy()
            residual = np.stack([y - (x/units) @ feedback for _, _, x, y, _, _ in rows])
            context = np.array([[1, g, g*g, h, h*g, h*g*g] for g, h, *_ in rows])
            targets = np.linalg.lstsq(context, residual.reshape(len(rows), -1), rcond=None)[0]
            coefficients = np.einsum('uf,cfj->cuj', np.linalg.pinv(basis), targets.reshape(6, DECISIONS, 12))
            with torch.no_grad():
                actor.phase.weight.copy_(torch.from_numpy(coefficients.reshape(-1,12).T))
                actor.feedback.weight.copy_(torch.from_numpy(feedback.T))
                errors = []
                for g,h,x,y,*_ in rows:
                    features = np.column_stack((clock[:,0], np.full(DECISIONS,g*stride_m),
                                                np.full(DECISIONS,h*.003), x)).astype(np.float32)
                    errors.append(actor(torch.from_numpy(features)).numpy() - y)
            curves[side] = float(np.mean(np.square(errors)))
            actor.save(directory/f'{side}.pt')
    manifest = dict(method='supervised radial-basis networks fitted to IK/inverse-dynamics demonstrations',
                    stride_m=stride_m, sway_m=sway, extra_lift_m=extra_lift, support_transfer=transfer,
                    landing_bias_m=landing_bias, feedback_damping=damping, contexts=contexts, rows_per_foot=2*DECISIONS*len(contexts),
                    training_mse=curves, sha256={s:sha256(directory/f'{s}.pt') for s in SIDES})
    root = Path(__file__).resolve().parents[2]
    manifest['sources_sha256'] = {name: sha256(root/name) for name in ('evolution/training/footsteps.py',
        'evolution/experiments/single_step_teacher.py', 'evolution/experiments/gait_reference.py',
        'core/locomotion/footsteps.py')}
    write_json(directory/'training.json', manifest)
    return manifest
