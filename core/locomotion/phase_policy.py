"""v3 adds explicit clock harmonics for learning short swing/landing transitions."""
import math
from pathlib import Path
from typing import Annotated
import numpy as np
import torch
from torch import nn
from pydantic import Field,FiniteFloat
from core.interfaces.spinal_command import CommandRecord
from core.locomotion.feedback_policy import FeedbackObservation,FeedbackActor
from core.locomotion.policy import PERIOD,WIDTH
from core.locomotion.protocol import AXES,SCALE,MotionCorrection
SCHEMA='g1-locomotion-feedback-v3'
OBS_SIZE=135

def harmonics(time):
    phase=2*math.pi*max(0.,time-2.)/PERIOD
    return tuple(v for k in range(4,9) for v in (math.sin(k*phase),math.cos(k*phase)))

class PhaseObservation(CommandRecord):
    values:Annotated[tuple[FiniteFloat,...],Field(min_length=OBS_SIZE,max_length=OBS_SIZE)]

    @classmethod
    def encode(cls,env,previous,time,target=(0.,0.,0.)):
        return cls(values=FeedbackObservation.encode(env,previous,time,target).values+harmonics(time))

class PhaseActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(OBS_SIZE,WIDTH),nn.Tanh(),nn.Linear(WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,12))

    @classmethod
    def from_feedback(cls,path):
        prior=FeedbackActor.load(path)
        actor=cls()
        weights=prior.state_dict()
        first=torch.zeros_like(actor.net[0].weight)
        first[:,:125]=weights['net.0.weight']
        weights['net.0.weight']=first
        actor.load_state_dict(weights)
        return actor.eval()

    @torch.inference_mode()
    def predict(self,observation):
        observation=PhaseObservation.model_validate(observation)
        return MotionCorrection.from_array(self.net(torch.tensor(observation.values,dtype=torch.float32)).clamp(-1,1).numpy())

    def save(self,path:Path):
        with path.open('xb') as stream:
            torch.save({'schema':SCHEMA,'axes':list(AXES),'scale':SCALE.tolist(),'weights':self.state_dict()},stream)

    @classmethod
    def load(cls,path):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['schema']!=SCHEMA or data['axes']!=list(AXES) or data['scale']!=SCALE.tolist():
            raise ValueError('incompatible phase feedback model')
        actor=cls();actor.load_state_dict(data['weights'],strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):raise ValueError('nonfinite model')
        return actor.eval()
