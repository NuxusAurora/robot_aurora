"""Reusable left/right neural motor primitives and contact-driven cerebellar sequencing."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from core.cerebellum.protocol import POLICY_PERIOD
from core.locomotion.protocol import AXES, SCALE, MotionCommand, MotionCorrection
from core.locomotion.single_step import DECISIONS


SIDES = ('left', 'right')
SCHEMA = 'g1-footstep-feedback-v1'
UNITS = 241
SENSOR_UNITS = (.04, .08, .03, .03, .04, .05, .1)


def other(side):
    return SIDES[1 - SIDES.index(side)]


def ankle(env, side):
    return env.data.body(side + '_ankle_roll_link').xpos


def ground(env, x, y):
    # Sample the sole footprint, including its toe, at the planned landing location.
    return max(env.terrain.height(x + dx, y + dy)
               for dx in (-.04, .04, .12) for dy in (-.025, .025))


@dataclass(frozen=True)
class FootFrame:
    side: str
    origin_x: float
    gap_m: float
    surface_rise_m: float
    heading_rad: float = 0.

    @classmethod
    def measure(cls, env, side, stride_m, heading_rad=0.):
        swing, support = ankle(env, side), ankle(env, other(side))
        floor = ground(env, *support[:2])
        c, s = math.cos(heading_rad), math.sin(heading_rad)
        gap = (support[0]-swing[0])*c + (support[1]-swing[1])*s
        forward = support[0]*c + support[1]*s + stride_m
        lateral = -swing[0]*s + swing[1]*c
        rise = ground(env, forward*c-lateral*s, forward*s+lateral*c) - floor
        mid = (swing + support)/2
        return cls(side, float(mid[0]*c + mid[1]*s), float(gap), rise, heading_rad)

    def observe(self, env, decision):
        state = env.last_verified_sample.state
        w, x, y, z = state.orientation
        roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
        pitch = math.asin(max(-1., min(1., 2 * (w*y - z*x))))
        mid = (ankle(env, 'left') + ankle(env, 'right')) / 2
        c, s = math.cos(self.heading_rad), math.sin(self.heading_rad)
        px, py = env.data.qpos[:2]
        vx, vy = state.linear_velocity[:2]
        wx, wy = state.angular_velocity[:2]
        return (decision / DECISIONS, self.gap_m, self.surface_rise_m,
                px*c + py*s - self.origin_x, -(px-mid[0])*s + (py-mid[1])*c,
                roll, pitch, vx*c+vy*s, -vx*s+vy*c, wx*c+wy*s)


class FootActor(nn.Module):
    """Radial basis neural policy conditioned on stance, ground ahead and live state."""
    def __init__(self, side, stride_m):
        super().__init__()
        if side not in SIDES or not .055 <= stride_m <= .11:
            raise ValueError('unsupported foot policy')
        self.side, self.stride_m = side, stride_m
        self.register_buffer('centers', torch.linspace(0., 1., UNITS), persistent=False)
        self.register_buffer('units', torch.tensor(SENSOR_UNITS), persistent=False)
        self.phase = nn.Linear(UNITS * 6, len(AXES), bias=False)
        self.feedback = nn.Linear(7, len(AXES), bias=False)

    def basis(self, phase):
        return torch.exp(-.5 * ((phase - self.centers) * ((UNITS - 1) / .86)).square())

    def forward(self, x):
        gap = (x[..., 1:2] / self.stride_m).clamp(-.2, 1.25)
        rise = (x[..., 2:3] / .003).clamp(-1.5, 1.5)
        context = torch.cat((torch.ones_like(gap), gap, gap.square(), rise, rise*gap, rise*gap.square()), -1)
        basis = self.basis(x[..., :1]).unsqueeze(-2) * context.unsqueeze(-1)
        return self.phase(basis.flatten(-2)) + self.feedback(x[..., 3:] / self.units)

    @torch.inference_mode()
    def predict(self, observation):
        x = torch.as_tensor(observation, dtype=torch.float32)
        if x.shape != (10,) or not torch.isfinite(x).all() or not 0 <= x[0] < 1:
            raise ValueError('invalid foot observation')
        action = self(x)
        if not torch.isfinite(action).all():
            raise ValueError('nonfinite foot policy output')
        return MotionCorrection.from_array(action.clamp(-1, 1).numpy())

    def save(self, path):
        with path.open('xb') as out:
            torch.save(dict(schema=SCHEMA, side=self.side, stride_m=self.stride_m, axes=list(AXES),
                            scale=SCALE.tolist(), weights=self.state_dict()), out)

    @classmethod
    def load(cls, file, side, stride_m):
        row = torch.load(file, map_location='cpu', weights_only=True)
        if (row['schema'], row['side'], row['stride_m'], row['axes'], row['scale']) != (
                SCHEMA, side, stride_m, list(AXES), SCALE.tolist()):
            raise ValueError('incompatible foot model')
        actor = cls(side, stride_m)
        actor.load_state_dict(row['weights'], strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError('invalid foot weights')
        return actor.eval()


class StepSequence:
    """Select the next spinal primitive only after a measured lift, forward landing and support."""
    def __init__(self, count, first):
        if type(count) is not int or not 1 <= count <= 20 or first not in SIDES:
            raise ValueError('invalid walking instruction')
        self.count, self.side = count, first
        self.completed = 0

    def command(self, sequence_id):
        if self.completed >= self.count:
            raise ValueError('all requested footfalls have already been executed')
        return MotionCommand(action='step_' + self.side, timeout_steps=DECISIONS * POLICY_PERIOD + 1,
                             sequence_id=sequence_id)

    def confirm(self, flights, grounded, advance_m, support_lost=False):
        if (self.completed >= self.count or flights != 1 or not grounded or support_lost
                or not math.isfinite(advance_m) or advance_m < .035):
            return False
        self.completed += 1
        self.side = other(self.side)
        return True
