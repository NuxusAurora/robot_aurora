"""Standalone CPU inference for the neural actor exported from PPO."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from core.cerebellum.protocol import ANKLES, OBS_SIZE, OFFSET_LIMIT_RAD, SCHEMA, StandCorrection, StandObservation

WIDTH = 48


class StandingActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_SIZE, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH),
                                 nn.Tanh(), nn.Linear(WIDTH, len(ANKLES)))

    def forward(self, features):
        return self.net(features)

    @torch.inference_mode()
    def unit_action(self, observation: StandObservation) -> np.ndarray:
        vector = torch.tensor(observation.values, dtype=torch.float32)
        if not torch.isfinite(vector).all():
            raise ValueError("nonfinite neural actor input")
        mean = self(vector)
        if not torch.isfinite(mean).all():
            raise ValueError("nonfinite neural actor output")
        return mean.clamp(-1., 1.).numpy()

    def predict(self, observation: StandObservation) -> StandCorrection:
        return StandCorrection.from_unit(self.unit_action(observation))

    def save(self, path: Path) -> None:
        with path.open("xb") as stream:
            torch.save({"schema": SCHEMA, "axes": list(ANKLES), "limit_rad": OFFSET_LIMIT_RAD,
                        "weights": self.state_dict()}, stream)

    @classmethod
    def load(cls, path: Path) -> "StandingActor":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["schema"] != SCHEMA or payload["axes"] != list(ANKLES)
                or payload["limit_rad"] != OFFSET_LIMIT_RAD):
            raise ValueError("incompatible standing actor protocol")
        actor = cls()
        actor.load_state_dict(payload["weights"], strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError("nonfinite actor weights")
        return actor.eval()
