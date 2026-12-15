"""Isolated neural correction policy for an ordinary stop requested during stepping."""
from pathlib import Path
import re
from typing import Annotated

import numpy as np
import torch
from pydantic import Field, FiniteFloat
from torch import nn

from core.cerebellum.protocol import POLICY_PERIOD
from core.interfaces.robot_state import RobotState
from core.interfaces.spinal_command import CommandRecord
from core.locomotion.protocol import AXES, SCALE, MotionCorrection

SCHEMA = 'g1-step-stop-v1'
BRAKE_DECISIONS = 80
STAND_TICKS = 200
OBS_SIZE = 17


class StopObservation(CommandRecord):
    values: Annotated[tuple[FiniteFloat, ...], Field(min_length=OBS_SIZE, max_length=OBS_SIZE)]

    @classmethod
    def encode(cls, state: RobotState, initial: MotionCorrection, decision: int):
        if not 0 <= decision < BRAKE_DECISIONS:
            raise ValueError('decision outside the braking interval')
        w, x, y, _ = state.orientation
        sign = -1 if w < 0 else 1
        return cls(values=(*initial.unit, (decision + 1) / BRAKE_DECISIONS,
                           sign * 2 * x, sign * 2 * y, *state.angular_velocity[:2]))


class StopActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(OBS_SIZE))
        self.register_buffer('scale', torch.ones(OBS_SIZE))
        self.net = nn.Sequential(nn.Linear(OBS_SIZE, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, len(AXES)))

    def forward(self, x):
        return self.net((x - self.mean) / self.scale)

    @torch.inference_mode()
    def predict(self, observation: StopObservation) -> MotionCorrection:
        obs = StopObservation.model_validate(observation)
        raw = self(torch.tensor(obs.values, dtype=torch.float32))
        if not torch.isfinite(raw).all():
            raise ValueError('nonfinite braking policy output')
        return MotionCorrection.from_array(raw.clamp(-1, 1).numpy())

    @staticmethod
    def _metadata(gait_sha256):
        if not re.fullmatch('[0-9a-f]{64}', gait_sha256):
            raise ValueError('expected a SHA-256 of the paired stepping actor')
        return dict(schema=SCHEMA, axes=list(AXES), scale=SCALE.tolist(),
                    policy_period_ticks=POLICY_PERIOD, brake_decisions=BRAKE_DECISIONS,
                    stand_ticks=STAND_TICKS, gait_sha256=gait_sha256)

    def save(self, path: Path, gait_sha256: str):
        metadata = self._metadata(gait_sha256)
        with path.open('xb') as stream:
            torch.save(dict(metadata, weights=self.state_dict()), stream)

    @classmethod
    def load(cls, path: Path, gait_sha256: str):
        data = torch.load(path, map_location='cpu', weights_only=True)
        if any(data.get(k) != v for k, v in cls._metadata(gait_sha256).items()):
            raise ValueError('incompatible stop model or stepping actor')
        actor = cls()
        actor.load_state_dict(data['weights'], strict=True)
        if not all(torch.isfinite(p).all() for p in actor.state_dict().values()) or (actor.scale <= 0).any():
            raise ValueError('invalid braking weights or normalization')
        return actor.eval()
