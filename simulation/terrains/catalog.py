"""Deterministic opt-in terrain scenes; the pinned source MJCF is never edited."""
import math
from typing import Annotated,Literal
import mujoco
import numpy as np
from pydantic import Field
from core.interfaces.spinal_command import CommandRecord
from simulation.robot import SCENE

class TerrainSpec(CommandRecord):
    kind: Literal['flat','slope','stairs','rough']='flat'
    slope_deg: Annotated[float,Field(ge=0,le=15,allow_inf_nan=False)]=0.
    friction: Annotated[float,Field(ge=.2,le=1.5,allow_inf_nan=False)]=1.
    height_m: Annotated[float,Field(gt=0,le=.06,allow_inf_nan=False)]=.02
    seed: Annotated[int,Field(ge=0,lt=2**32)]=0

class Terrain:
    def __init__(self,spec=TerrainSpec()):
        self.spec=TerrainSpec.model_validate(spec)
        spec=self.spec
        self.boxes=[]
        if spec.kind=='stairs':
            for i in range(5):
                self.boxes.append((.5+i*.3,0.,.15,.5,(i+1)*spec.height_m))
        elif spec.kind=='rough':
            rng=np.random.default_rng(spec.seed)
            for i in range(12):
                for j in range(4):
                    self.boxes.append((.4+i*.12,(j-1.5)*.15,.06,.075,float(rng.uniform(.001,spec.height_m))))

    def height(self,x,y):
        if self.spec.kind=='slope':return math.tan(math.radians(self.spec.slope_deg))*x
        return max((h for cx,cy,hx,hy,h in self.boxes if abs(x-cx)<=hx and abs(y-cy)<=hy),default=0.)

    def compile(self):
        spec=mujoco.MjSpec.from_file(str(SCENE))
        floor=spec.geom('floor')
        floor.friction=(self.spec.friction,.005,.0001)
        floor.priority=1
        if self.spec.kind=='slope':
            angle=-math.radians(self.spec.slope_deg)
            floor.quat=(math.cos(angle/2),0,math.sin(angle/2),0)
        for i,(x,y,hx,hy,height) in enumerate(self.boxes):
            spec.worldbody.add_geom(name=f'terrain_{i}',type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(x,y,height/2),size=(hx,hy,height/2),friction=(self.spec.friction,.005,.0001),
                rgba=(.4,.5,.6,1),priority=1)
        model=spec.compile()
        if self.spec.kind=='slope':
            key=model.key('stand').id
            angle=-math.radians(self.spec.slope_deg)
            x,z=model.key_qpos[key,0],model.key_qpos[key,2]
            model.key_qpos[key,0]=math.cos(angle)*x+math.sin(angle)*z
            model.key_qpos[key,2]=-math.sin(angle)*x+math.cos(angle)*z
            model.key_qpos[key,3:7]=(math.cos(angle/2),0,math.sin(angle/2),0)
        return model
