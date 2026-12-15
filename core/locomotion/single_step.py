"""Neural candidate for one forward step on the standard flat G1 scene."""
import math
from pathlib import Path

import torch
from torch import nn

from core.cerebellum.protocol import POLICY_PERIOD
from core.locomotion.protocol import AXES, SCALE, MotionCorrection


SCHEMA = 'g1-single-forward-step-v2'
INITIAL_SCHEMA = 'g1-single-forward-step-v1'
DECISIONS = 600  # 12 simulated seconds at 50 Hz
CLOCK_SIZE = 9
STATE_SIZE = 7
PHASE_UNITS = 201


def observation(env, decision):
    if not 0 <= decision < DECISIONS:
        raise ValueError('decision outside the single step')
    phase = decision / DECISIONS
    clock = [phase]
    for harmonic in range(1, 5):
        angle = 2 * math.pi * harmonic * phase
        clock.extend((math.sin(angle), math.cos(angle)))
    return (*clock, *body_feedback(env))


def body_feedback(env):
    """Pelvis position, attitude and velocity in the standing reference frame."""
    state = env.last_verified_sample.state
    w, x, y, z = state.orientation
    roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = math.asin(max(-1., min(1., 2 * (w*y - z*x))))
    root = env.data.qpos[:2]
    feet_y = [env.data.body(side + '_ankle_roll_link').xpos[1] for side in ('left', 'right')]
    # Root X is relative to the reset keyframe. Lateral position is relative to the feet.
    return (root[0] - env.model.key_qpos[env.robot.stand_key, 0],
            root[1] - sum(feet_y) / 2, roll, pitch,
            *state.linear_velocity[:2], state.angular_velocity[0])


class SingleStepActor(nn.Module):
    """The phase network and the sensor projection are fitted on demonstrations."""
    def __init__(self, *, refine_phase=True):
        super().__init__()
        self.phase_net = nn.Sequential(nn.Linear(CLOCK_SIZE, 80), nn.Tanh(),
                                       nn.Linear(80, 80), nn.Tanh(), nn.Linear(80, len(AXES)))
        self.sensors = nn.Linear(STATE_SIZE, len(AXES), bias=False)
        self.register_buffer('sensor_units', torch.tensor([.04, .08, .03, .03, .04, .05, .10]))
        self.refine_phase = refine_phase
        if refine_phase:
            self.register_buffer('centers', torch.linspace(0., 1., PHASE_UNITS), persistent=False)
            self.local_phase = nn.Linear(PHASE_UNITS, len(AXES), bias=False)
            nn.init.zeros_(self.local_phase.weight)

    def phase_basis(self, phase):
        distance = (phase - self.centers) * ((PHASE_UNITS - 1) / .85)
        return torch.exp(-.5 * distance.square())

    def forward(self, x):
        action = self.phase_net(x[..., :CLOCK_SIZE]) + self.sensors(x[..., CLOCK_SIZE:] / self.sensor_units)
        if self.refine_phase:
            action = action + self.local_phase(self.phase_basis(x[..., :1]))
        return action

    @torch.inference_mode()
    def predict(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        if x.shape != (CLOCK_SIZE + STATE_SIZE,) or not torch.isfinite(x).all():
            raise ValueError('invalid single-step observation')
        raw = self(x)
        if not torch.isfinite(raw).all():
            raise ValueError('nonfinite single-step network output')
        return MotionCorrection.from_array(raw.clamp(-1, 1).numpy())

    def metadata(self):
        metadata = dict(schema=SCHEMA if self.refine_phase else INITIAL_SCHEMA, axes=list(AXES),
                        scale=SCALE.tolist(), decisions=DECISIONS, period_ticks=POLICY_PERIOD)
        if self.refine_phase:
            metadata['phase_units'] = PHASE_UNITS
        return metadata

    def save(self, path: Path):
        with path.open('xb') as stream:
            torch.save(dict(**self.metadata(), weights=self.state_dict()), stream)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        actor = cls(refine_phase=data.get('schema') == SCHEMA)
        if any(data.get(k) != v for k, v in actor.metadata().items()):
            raise ValueError('incompatible single-step model')
        actor.load_state_dict(data['weights'], strict=True)
        if (not all(torch.isfinite(p).all() for p in actor.state_dict().values())
                or (actor.sensor_units <= 0).any()):
            raise ValueError('nonfinite single-step weights')
        return actor.eval()
