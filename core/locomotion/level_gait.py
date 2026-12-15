"""Learned continuous gait for the isolated 16 cm standard-flat experiment."""
from dataclasses import dataclass

import torch
from torch import nn

from core.cerebellum.protocol import POLICY_PERIOD
from core.locomotion.footsteps import SENSOR_UNITS, SIDES
from core.locomotion.protocol import AXES, SCALE, MotionCorrection


INITIAL_SCHEMA = 'g1-level-gait-feedback-v1'
SCHEMA = 'g1-level-gait-feedback-v2'
STRIDE_M = .16
STEP_FRAMES = 80  # 1.6 s at the 50 Hz policy rate
LEAD_FRAMES = 90
TAIL_FRAMES = 65
STAGES = ('start', 'after_start', 'cruise', 'before_stop', 'stop')
UNITS = 101


@dataclass(frozen=True)
class GaitPhase:
    side: str
    stage: str
    frames: int
    origin_m: float

    @property
    def head(self):
        return SIDES.index(self.side) * len(STAGES) + STAGES.index(self.stage)


def sequence(steps, first):
    if type(steps) is not int or not 4 <= steps <= 10 or first not in SIDES:
        raise ValueError('level gait requires 4–10 steps and a left or right starting foot')
    stages = ('start', 'after_start', *('cruise' for _ in range(steps - 4)), 'before_stop', 'stop')
    phases = []
    for i, stage in enumerate(stages):
        frames = STEP_FRAMES + (LEAD_FRAMES if i == 0 else 0) + (TAIL_FRAMES if i == steps-1 else 0)
        side = SIDES[(SIDES.index(first) + i) % len(SIDES)]
        phases.append(GaitPhase(side, stage, frames, i * STRIDE_M))
    return phases


class LevelGaitActor(nn.Module):
    """A radial-basis phase network with a learned projection of seven body sensors."""
    def __init__(self, *, normalize_basis=True):
        super().__init__()
        self.normalize_basis = normalize_basis
        self.register_buffer('centers', torch.linspace(0., 1., UNITS), persistent=False)
        self.register_buffer('sensor_units', torch.tensor(SENSOR_UNITS), persistent=False)
        self.phase_weights = nn.Parameter(torch.zeros(len(SIDES) * len(STAGES), UNITS, len(AXES)))
        self.feedback = nn.Linear(len(SENSOR_UNITS), len(AXES), bias=False)

    def basis(self, progress):
        activity = torch.exp(-.5 * ((progress[..., None] - self.centers) * ((UNITS - 1) / .85)).square())
        # A constant target must stay constant through the first and last phase centres.
        return activity / activity.sum(dim=-1, keepdim=True) if self.normalize_basis else activity

    def forward(self, head, progress, state):
        return self.basis(progress) @ self.phase_weights[head] + self.feedback(state / self.sensor_units)

    @torch.inference_mode()
    def predict(self, phase, frame, state):
        x = torch.as_tensor(state, dtype=torch.float32)
        if not 0 <= frame < phase.frames or x.shape != (len(SENSOR_UNITS),) or not torch.isfinite(x).all():
            raise ValueError('invalid level gait observation')
        output = self(phase.head, x.new_tensor(frame / (phase.frames - 1)), x)
        if not torch.isfinite(output).all():
            raise ValueError('nonfinite level gait output')
        return MotionCorrection.from_array(output.clamp(-1, 1).numpy())

    def metadata(self):
        return dict(schema=SCHEMA if self.normalize_basis else INITIAL_SCHEMA, stride_m=STRIDE_M, step_frames=STEP_FRAMES,
                    lead_frames=LEAD_FRAMES, tail_frames=TAIL_FRAMES, period_ticks=POLICY_PERIOD,
                    stages=list(STAGES), sides=list(SIDES), axes=list(AXES), scale=SCALE.tolist(),
                    phase_units=UNITS, sensor_units=list(SENSOR_UNITS))

    def save(self, path):
        with path.open('xb') as stream:
            torch.save(dict(metadata=self.metadata(), weights=self.state_dict()), stream)

    @classmethod
    def load(cls, source):
        data = torch.load(source, map_location='cpu', weights_only=True)
        actor = cls(normalize_basis=data['metadata'].get('schema') != INITIAL_SCHEMA)
        if data['metadata'] != actor.metadata():
            raise ValueError('incompatible level gait model')
        actor.load_state_dict(data['weights'], strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError('nonfinite level gait weights')
        return actor.eval()
