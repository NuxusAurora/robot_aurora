"""A shared, mirrored neural residual on a pair of frozen NB-11 foot policies."""
import hashlib
import json
from io import BytesIO

import numpy as np
import torch
from torch import nn

from core.locomotion.footsteps import FootActor, SIDES
from core.locomotion.single_step import DECISIONS
from core.locomotion.protocol import AXES, MotionCorrection


SCHEMA = 'g1-footstep-slope-residual-v1'
SHAPE = (len(AXES), 5)
STRIDE = .08
TIMED_SCHEMA = 'g1-footstep-slope-timing-v1'
MAX_SHORTENING = .35


def base_id(blobs):
    hashes = [hashlib.sha256(blobs[side]).hexdigest() for side in SIDES]
    return hashlib.sha256(json.dumps([STRIDE, *hashes]).encode()).hexdigest()


class ResidualFoot(nn.Module):
    """Weights use right-swing coordinates; the left foot mirrors joints and roll."""

    def __init__(self, parent, weights):
        super().__init__()
        self.parent = parent.requires_grad_(False).eval()
        weights = torch.as_tensor(weights, dtype=torch.float32)
        if weights.shape != SHAPE or not torch.isfinite(weights).all():
            raise ValueError('invalid residual weights')
        self.readout = nn.Linear(SHAPE[1], SHAPE[0], bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(weights)
        self.register_buffer('mirror', torch.tensor([1., -1., -1., 1., 1., -1.]).repeat(2))

    def forward(self, x):
        phase, rise = x[..., 0], x[..., 2]
        # Measured landing rise per horizontal stride. It precedes the parent's mm-scale clamp.
        grade = (rise / (STRIDE * .035)).clamp(-3, 3)
        lift = torch.exp(-.5 * ((phase - .46) / .14).square())
        landing = torch.exp(-.5 * ((phase - .69) / .14).square())
        pitch = torch.tanh(x[..., 6] / .06 + x[..., 7] / .30)
        roll = torch.tanh(x[..., 5] / .06 + x[..., 9] / .35)
        left = self.parent.side == 'left'
        features = torch.stack((torch.ones_like(phase), lift, landing, lift * pitch,
                                landing * (-roll if left else roll)), dim=-1)
        delta = self.readout(features) * grade.unsqueeze(-1)
        if left:
            delta = torch.roll(delta, 6, dims=-1) * self.mirror
        return (self.parent(x).clamp(-1, 1) + delta).clamp(-1, 1)

    @torch.inference_mode()
    def predict(self, observation):
        x = torch.as_tensor(observation, dtype=torch.float32)
        if x.shape != (10,) or not torch.isfinite(x).all() or not 0 <= x[0] < 1:
            raise ValueError('invalid foot observation')
        return MotionCorrection.from_array(self(x).numpy())


def load_pair(blobs, checkpoint):
    if checkpoint['schema'] != SCHEMA or checkpoint['base_id'] != base_id(blobs):
        raise ValueError('incompatible residual or flat parent')
    return {side: ResidualFoot(FootActor.load(BytesIO(blobs[side]), side, STRIDE),
                               checkpoint['weights']).eval() for side in SIDES}


def checkpoint(weights, parent_id):
    weights = np.asarray(weights, dtype=np.float32)
    if weights.shape != SHAPE or not np.isfinite(weights).all():
        raise ValueError('invalid residual weights')
    return dict(schema=SCHEMA, base_id=parent_id, weights=weights.tolist())


def timed_checkpoint(weights, parent_id, shortening):
    if not np.isfinite(shortening) or not 0. <= shortening <= MAX_SHORTENING:
        raise ValueError('invalid slope timing parameter')
    return dict(schema=TIMED_SCHEMA, residual=checkpoint(weights, parent_id), shortening=float(shortening))


def cycle_length(shortening, rise_m):
    if not np.isfinite(rise_m) or not 0. <= shortening <= MAX_SHORTENING:
        raise ValueError('invalid footstep timing input')
    grade = min(1., abs(rise_m) / (STRIDE * .035))
    return round(DECISIONS * (1. - shortening * grade))
