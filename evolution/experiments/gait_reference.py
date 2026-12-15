"""Offline inverse-kinematics curriculum generator, NOT a learned controller."""
import math
import mujoco
import numpy as np
from simulation.robot import G1Robot,SCENE
from core.locomotion.protocol import AXES,SCALE

def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*t*(10+t*(-15+6*t))

class GaitReference:
    def __init__(self,period=6.,stride=.06,clearance=.015,sway=.095,transfer=.3,swing_start=.35,swing_duration=.4):
        self.model=mujoco.MjModel.from_xml_path(str(SCENE))
        self.data=mujoco.MjData(self.model)
        self.robot=G1Robot(self.model)
        mujoco.mj_resetDataKeyframe(self.model,self.data,self.robot.stand_key)
        mujoco.mj_forward(self.model,self.data)
        self.initial=self.data.qpos.copy()
        self.feet=[self.model.body(f'{side}_ankle_roll_link').id for side in ('left','right')]
        self.origins=[self.data.xpos[body].copy() for body in self.feet]
        self.rotations=[self.data.xmat[body].reshape(3,3).copy() for body in self.feet]
        self.qindices=[int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in AXES]
        self.vindices=[int(self.model.jnt_dofadr[self.model.joint(name).id]) for name in AXES]
        for side in range(2):
            self.data.qpos[self.qindices[side*6+3]]=.05
        self.period,self.stride,self.clearance,self.sway=period,stride,clearance,sway
        self.transfer,self.swing_start,self.swing_duration=transfer,swing_start,swing_duration

    def targets(self,time):
        pelvis=self.initial[:3].copy()
        feet=[p.copy() for p in self.origins]
        settle=smooth(time/2.)
        pelvis[2]-=.025*settle
        if time<2:
            return pelvis,feet
        t=time-2
        half=self.period/2
        index=int(t/half)
        u=(t/half)%1
        support=index%2
        swing=1-support
        for side in (0,1):
            completed=(index+1-side)//2 if side==1 else index//2
            # right swings first, then left; the first right foot lands one stride ahead.
            completed=(index+1)//2 if side==1 else index//2
            feet[side][0]+=completed*self.stride
        direction=1 if support==0 else -1
        prior=0 if index==0 else -direction*self.sway
        pelvis[1]=prior+(direction*self.sway-prior)*smooth(u/self.transfer)
        pelvis[0]=self.initial[0]+index*self.stride/2 + self.stride/2*smooth((u-.7)/.3)
        progress=smooth((u-self.swing_start)/self.swing_duration)
        feet[swing][0]+=self.stride*progress
        feet[swing][2]+=self.clearance*math.sin(math.pi*progress)**2
        return pelvis,feet

    def orientations(self, time):
        return (1, 0, 0, 0), self.rotations

    def action(self,time):
        pelvis,feet=self.targets(time)
        self.data.qpos[:3]=pelvis
        quaternion, rotations = self.orientations(time)
        self.data.qpos[3:7]=quaternion
        jp=np.zeros((3,self.model.nv));jr=jp.copy()
        for _ in range(25):
            mujoco.mj_forward(self.model,self.data)
            worst=0.
            for side,body in enumerate(self.feet):
                rotation=self.data.xmat[body].reshape(3,3)
                angular=.5*sum((np.cross(rotation[:,j],rotations[side][:,j]) for j in range(3)))
                error=np.r_[feet[side]-self.data.xpos[body],angular]
                worst=max(worst,float(np.linalg.norm(error)))
                mujoco.mj_jacBody(self.model,self.data,jp,jr,body)
                columns=self.vindices[side*6:side*6+6]
                jac=np.r_[jp[:,columns],jr[:,columns]]
                dq=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-6,error)
                for q,delta,col in zip(self.qindices[side*6:side*6+6],dq,columns):
                    self.data.qpos[q]+=np.clip(delta,-.08,.08)
                    jid=int(self.model.dof_jntid[col])
                    lo,hi=self.model.jnt_range[jid]
                    if 'knee' in self.model.joint(jid).name:lo=0.
                    self.data.qpos[q]=np.clip(self.data.qpos[q],lo,hi)
            if worst<1e-6:
                break
        return np.clip((self.data.qpos[self.qindices]-self.initial[self.qindices])/SCALE,-1,1)
