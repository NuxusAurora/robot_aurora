"""Versioned simulation feedback actor; v1 weight files remain incompatible.

The extra 17 inputs are simulated state-estimator/terrain-sensor values, not
an executable controller: root displacement (2), relative foot positions (6),
and local terrain height relative to pelvis (9), all in metres/world axes.
"""
from pathlib import Path
from typing import Annotated
import numpy as np
import torch
from torch import nn
from pydantic import Field, FiniteFloat
from core.interfaces.spinal_command import CommandRecord
from core.locomotion.policy import MotionObservation, WIDTH
from core.locomotion.protocol import AXES, SCALE, MotionCorrection

SCHEMA = 'g1-locomotion-feedback-v2'
OBS_SIZE = 125

class FeedbackObservation(CommandRecord):
    values: Annotated[tuple[FiniteFloat, ...], Field(min_length=OBS_SIZE, max_length=OBS_SIZE)]

    @classmethod
    def encode(cls, env, previous, time, target=(0., 0., 0.)):
        basic = MotionObservation.encode(env.last_verified_sample, previous, time, target).values
        base = env.data.qpos[:3]
        origin = env.model.key_qpos[env.robot.stand_key, :3]
        feet = np.concatenate([env.data.xpos[env.model.body(f'{side}_ankle_roll_link').id] - base
                               for side in ('left', 'right')])
        heights = [env.terrain.height(base[0]+dx, base[1]+dy)-base[2]
                   for dx in (-.2, 0., .2) for dy in (-.2, 0., .2)]
        extra = np.concatenate((base[:2]-origin[:2], feet, heights))
        return cls(values=basic+tuple(map(float, extra)))

class FeedbackActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_SIZE, WIDTH), nn.Tanh(),
                                 nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 12))

    @torch.inference_mode()
    def predict(self, observation):
        observation = FeedbackObservation.model_validate(observation)
        action = self.net(torch.tensor(observation.values, dtype=torch.float32)).clamp(-1, 1).numpy()
        return MotionCorrection.from_array(action)

    def save(self, path: Path):
        with path.open('xb') as stream:
            torch.save({'schema': SCHEMA, 'axes': list(AXES), 'scale': SCALE.tolist(),
                        'weights': self.state_dict()}, stream)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data['schema'] != SCHEMA or data['axes'] != list(AXES) or data['scale'] != SCALE.tolist():
            raise ValueError('incompatible feedback locomotion model')
        actor = cls()
        actor.load_state_dict(data['weights'], strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError('nonfinite model')
        return actor.eval()
