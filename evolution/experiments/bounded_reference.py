"""Offline IK reference that rejects unattainable action targets instead of clipping.

It is a training-data generator, never a deployed neural controller.
"""
import numpy as np
from evolution.experiments.gait_reference import GaitReference, smooth
from core.locomotion.protocol import SCALE

class BoundedGaitReference(GaitReference):
    def __init__(self, *, crouch=.01, **kwargs):
        if not np.isfinite(crouch) or not 0 <= crouch <= .025:
            raise ValueError('crouch must be finite and between 0 and .025 metres')
        self.crouch = crouch
        super().__init__(**kwargs)

    def targets(self, time):
        pelvis, feet = super().targets(time)
        pelvis[2] += (.025-self.crouch)*smooth(time/2.)
        return pelvis, feet

    def action(self, time):
        super().action(time)
        raw = (self.data.qpos[self.qindices]-self.initial[self.qindices])/SCALE
        if not np.isfinite(raw).all() or (np.abs(raw)>1.+1e-8).any():
            raise ValueError(f'IK reference exceeds motion action envelope at t={time}')
        return np.clip(raw,-1.,1.)
