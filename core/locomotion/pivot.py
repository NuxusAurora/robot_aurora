"""Body-relative observations and a trained neural policy for two alternating pivot steps."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from core.locomotion.footsteps import ankle
from core.locomotion.protocol import AXES, SCALE, MotionCorrection


SCHEMA = 'g1-pivot-feedback-v1'
HALF_FRAMES = 300
FRAMES = 2 * HALF_FRAMES
MAX_INCREMENT_DEG = 24.
UNITS = 241
SENSORS = ('pelvis_forward', 'pelvis_lateral', 'roll', 'pitch', 'forward_speed',
           'lateral_speed', 'roll_rate', 'relative_yaw', 'yaw_rate')
SENSOR_UNITS = (.04, .08, .03, .03, .04, .05, .1, .25, .12)


def heading(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def angle_delta(current, previous):
    return math.atan2(math.sin(current - previous), math.cos(current - previous))


def local_xy(vector, yaw):
    x, y = vector[:2]
    c, s = math.cos(yaw), math.sin(yaw)
    return (c*x + s*y, -s*x + c*y)


@dataclass(frozen=True)
class PivotFrame:
    origin: tuple
    start_yaw: float

    @classmethod
    def measure(cls, env):
        center = (ankle(env, 'left') + ankle(env, 'right'))[:2] / 2
        return cls(tuple(center), heading(env.last_verified_sample.state.orientation))

    def observe(self, env):
        state = env.last_verified_sample.state
        w, x, y, z = state.orientation
        yaw = heading(state.orientation)
        roll = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = math.asin(max(-1., min(1., 2*(w*y - z*x))))
        return (*local_xy(env.data.qpos[:2] - self.origin, yaw), roll, pitch,
                *local_xy(state.linear_velocity, yaw), local_xy(state.angular_velocity, yaw)[0],
                angle_delta(yaw, self.start_yaw), state.angular_velocity[2])


class PivotActor(nn.Module):
    """Radial-basis phase features fitted jointly across signed angular increments."""
    def __init__(self):
        super().__init__()
        self.register_buffer('centers', torch.linspace(0., 1., UNITS), persistent=False)
        self.register_buffer('units', torch.tensor(SENSOR_UNITS), persistent=False)
        self.phase = nn.Linear(UNITS * 3, len(AXES), bias=False)
        self.feedback = nn.Linear(len(SENSORS), len(AXES), bias=False)

    def basis(self, progress):
        return torch.exp(-.5 * ((progress - self.centers) * ((UNITS - 1) / .86)).square())

    def forward(self, progress, fraction, state):
        context = torch.cat((torch.ones_like(fraction), fraction, fraction.square()), dim=-1)
        phase = self.basis(progress).unsqueeze(-2) * context.unsqueeze(-1)
        return self.phase(phase.flatten(-2)) + self.feedback(state / self.units)

    @torch.inference_mode()
    def predict(self, frame, degrees, sensors):
        if not 0 <= frame < FRAMES or not 0 < abs(degrees) <= MAX_INCREMENT_DEG:
            raise ValueError('invalid pivot phase or angular increment')
        state = torch.as_tensor(sensors, dtype=torch.float32)
        if state.shape != (len(SENSORS),) or not torch.isfinite(state).all():
            raise ValueError('invalid pivot feedback')
        if degrees < 0:
            state = state * state.new_tensor((1,-1,-1,1,1,-1,-1,-1,-1))
        action = self(torch.tensor([frame / FRAMES]), torch.tensor([abs(degrees) / MAX_INCREMENT_DEG]), state)
        if degrees < 0:
            action = action.reshape(2, 6).flip((0,)) * action.new_tensor((1,-1,-1,1,1,-1))
            action = action.flatten()
        if not torch.isfinite(action).all():
            raise ValueError('nonfinite pivot policy output')
        return MotionCorrection.from_array(action.clamp(-1, 1).numpy())

    @staticmethod
    def metadata():
        return dict(schema=SCHEMA, axes=list(AXES), scale=SCALE.tolist(), sensors=list(SENSORS),
                    frames=FRAMES, increment_deg=MAX_INCREMENT_DEG)

    def save(self, path):
        with path.open('xb') as stream:
            torch.save(dict(**self.metadata(), weights=self.state_dict()), stream)

    @classmethod
    def load(cls, file):
        row = torch.load(file, map_location='cpu', weights_only=True)
        if any(row.get(k) != v for k, v in cls.metadata().items()):
            raise ValueError('incompatible pivot policy')
        actor = cls()
        actor.load_state_dict(row['weights'], strict=True)
        if not all(torch.isfinite(weight).all() for weight in actor.parameters()):
            raise ValueError('invalid pivot weights')
        return actor.eval()
