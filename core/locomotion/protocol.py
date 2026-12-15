"""Separate versioned locomotion interface. No extension of standing-v1 weights."""
from typing import Annotated, Literal
import numpy as np
from pydantic import Field, FiniteFloat
from core.interfaces.spinal_command import CommandRecord

SCHEMA = 'g1-locomotion-v1'
AXES = tuple(f'{side}_{joint}_joint' for side in ('left','right')
             for joint in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'))
SCALE = np.array((.5,.22,.3,.8,.5,.22)*2)
MotionName = Literal['step_in_place','walk_forward','walk_backward','turn_left','turn_right','settle_from_step',
                     'step_left','step_right','jump_in_place']

class MotionCommand(CommandRecord):
    action: MotionName
    timeout_steps: Annotated[int, Field(ge=1,le=15000)]
    sequence_id: Annotated[int, Field(gt=0)]
    speed: Annotated[FiniteFloat, Field(ge=0,le=.12)] = .03

class MotionCorrection(CommandRecord):
    unit: Annotated[tuple[Annotated[FiniteFloat,Field(ge=-1,le=1)],...], Field(min_length=12,max_length=12)]

    @classmethod
    def from_array(cls, values):
        array=np.asarray(values)
        if array.shape!=(12,) or array.dtype.kind not in 'fi' or not np.isfinite(array).all() or (np.abs(array)>1).any():
            raise ValueError('expected twelve finite neural actions in [-1,1]')
        return cls(unit=tuple(map(float,array)))

    def offsets(self):
        checked=type(self).model_validate(self)
        if any(abs(v)>1 for v in checked.unit):
            raise ValueError('motion correction exceeds unit range')
        return np.array(checked.unit)*SCALE
