"""Isolated faster level-gait policy with pelvis heading and angular-rate feedback."""
import math

import torch
from torch import nn

from core.locomotion.footsteps import SENSOR_UNITS
from core.locomotion.level_gait import LevelGaitActor
from core.locomotion.protocol import AXES, MotionCorrection


SCHEMA = 'g1-brisk-pelvis-feedback-v1'
UNITS = (*SENSOR_UNITS, .03, .10, .10)


def valid_clock(frames):
    # The existing walk_forward command admits up to 0.12 m/s at a 0.16 m stride.
    return type(frames) is int and 67 <= frames <= 79


def angular_feedback(state):
    w, x, y, z = state.orientation
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return yaw, state.angular_velocity[1], state.angular_velocity[2]


class BriskGaitActor(LevelGaitActor):
    uses_angular_feedback = True

    def __init__(self, step_frames):
        if not valid_clock(step_frames):
            raise ValueError('unsupported brisk gait clock')
        super().__init__()
        self.step_frames = step_frames
        self.sensor_units = torch.tensor(UNITS)
        self.feedback = nn.Linear(len(UNITS), len(AXES), bias=False)

    def metadata(self):
        return super().metadata() | dict(schema=SCHEMA, step_frames=self.step_frames,
                                        sensor_units=list(UNITS), extra_sensors=['yaw', 'world_wy', 'world_wz'])

    @torch.inference_mode()
    def predict(self, phase, frame, state):
        x = torch.as_tensor(state, dtype=torch.float32)
        if (type(frame) is not int or not 0 <= frame < phase.frames
                or x.shape != (len(UNITS),) or not torch.isfinite(x).all()):
            raise ValueError('invalid brisk gait observation')
        action = self(phase.head, x.new_tensor(frame / (phase.frames-1)), x)
        if not torch.isfinite(action).all():
            raise ValueError('nonfinite brisk gait action')
        return MotionCorrection.from_array(action.clamp(-1, 1).numpy())

    @classmethod
    def load(cls, source):
        data = torch.load(source, map_location='cpu', weights_only=True)
        meta = data['metadata']
        actor = cls(meta['step_frames'])
        if meta != actor.metadata():
            raise ValueError('incompatible brisk gait snapshot')
        actor.load_state_dict(data['weights'], strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError('invalid brisk gait weights')
        return actor.eval()
