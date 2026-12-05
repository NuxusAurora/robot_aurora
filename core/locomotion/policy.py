"""Standalone neural locomotion actor and its versioned observation encoder."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from pydantic import Field,FiniteFloat
from typing import Annotated
from core.interfaces.spinal_command import CommandRecord
from core.cerebellum.protocol import StandObservation
from core.locomotion.protocol import SCHEMA,AXES,SCALE,MotionCorrection

OBS_SIZE=108
WIDTH=128
PERIOD=12.

class MotionObservation(CommandRecord):
    values: Annotated[tuple[FiniteFloat,...],Field(min_length=OBS_SIZE,max_length=OBS_SIZE)]

    @classmethod
    def encode(cls,sample,previous,time,target=(0.,0.,0.)):
        basic=StandObservation.from_sample(sample,target_velocity=target).values[:88]
        phase=2*math.pi*max(0,time-2)/PERIOD
        clock=tuple(v for k in (1,2,3) for v in (math.sin(k*phase),math.cos(k*phase)))
        clock+=(min(1.,time/2),min(1.,max(0.,time-2)/PERIOD))
        return cls(values=basic+clock+tuple(map(float,previous)))

class MotionActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(OBS_SIZE,WIDTH),nn.Tanh(),nn.Linear(WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,12))

    @torch.inference_mode()
    def predict(self,observation):
        observation=MotionObservation.model_validate(observation)
        action=self.net(torch.tensor(observation.values,dtype=torch.float32)).clamp(-1,1).numpy()
        return MotionCorrection.from_array(action)

    def save(self,path:Path):
        with path.open('xb') as stream:
            torch.save({'schema':SCHEMA,'axes':list(AXES),'scale':SCALE.tolist(),'weights':self.state_dict()},stream)

    @classmethod
    def load(cls,path):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['schema']!=SCHEMA or data['axes']!=list(AXES) or data['scale']!=SCALE.tolist():
            raise ValueError('incompatible locomotion model')
        actor=cls();actor.load_state_dict(data['weights'],strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):raise ValueError('nonfinite model')
        return actor.eval()
