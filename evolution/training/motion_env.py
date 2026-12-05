"""Guarded PPO stepping curriculum; kinematic reference is a labeled training target only."""
import math
from pathlib import Path
import gymnasium as gym
import numpy as np
from core.guardian.safety import SafetyTrip
from core.locomotion.protocol import MotionCommand,MotionCorrection,AXES
from core.locomotion.policy import OBS_SIZE,MotionObservation,PERIOD
from simulation.motion_env import MotionEnv

REFERENCE=Path(__file__).resolve().parents[2]/'artifacts/reports/nb08/reference.npz'

class MotionTrainingEnv(gym.Env):
    def __init__(self,horizon=650,reference=REFERENCE):
        self.physics=MotionEnv('motion-training')
        self.horizon=horizon
        with np.load(reference) as archive:
            self.reference={key:archive[key] for key in archive.files}
        self.action_space=gym.spaces.Box(-1.,1.,(12,),np.float32)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(OBS_SIZE,),np.float32)
        self.done=True
        self.foot_ids=[[g for g,s in self.physics.robot.foot_geoms.items() if s==side] for side in ('left','right')]

    def target(self,time):
        index=min(len(self.reference['actions'])-1,int(round(time/.02)))
        return self.reference['actions'][index],self.reference['pelvis'][index],self.reference['feet'][index]

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.physics.reset(0.,roll_rad=float(self.np_random.uniform(-.002,.002)),pitch_rad=float(self.np_random.uniform(-.002,.002)))
        self.physics.submit_motion(MotionCommand(action='step_in_place',timeout_steps=self.horizon*10,sequence_id=1))
        self.previous=np.zeros(12,dtype=np.float32)
        self.decisions=0;self.done=False;self.failure=None
        self.energy=0.;self.peak_speed=0.;self.max_tilt=0.;self.flight=[0,0];self.lifts=[0,0]
        self.was_flying=[False,False]
        return self.observe(),{}

    def observe(self):
        return np.array(MotionObservation.encode(self.physics.last_verified_sample,self.previous,
                                                 self.physics.data.time).values,dtype=np.float32)

    def step(self,action):
        if self.done:raise RuntimeError('reset before step')
        correction=MotionCorrection.from_array(action)
        physics=self.physics
        try:
            for _ in range(10):
                physics.step(correction=correction)
                state=physics.last_verified_sample.state
                self.energy+=sum(abs(t*v) for t,v in zip(physics.data.actuator_force,state.joint_velocity))*.002
                self.peak_speed=max(self.peak_speed,*map(abs,state.joint_velocity))
                tilt=2*math.asin(min(1.,math.hypot(*state.orientation[1:3])))
                self.max_tilt=max(self.max_tilt,tilt)
                if tilt>.30 or state.base_height<.69:
                    self.failure='fall'
                    physics.submit({'action':'emergency_stop','sequence_id':999})
                    break
        except SafetyTrip:
            self.failure='guardian'
        self.decisions+=1
        sample=physics.last_verified_sample
        desired,pelvis,feet=self.target(physics.data.time)
        actual=np.array([physics.data.xpos[physics.model.body(f'{s}_ankle_roll_link').id] for s in ('left','right')])
        foot_error=float(np.sum((actual-feet)**2))
        position_error=float(np.sum((physics.data.qpos[:3]-pelvis)**2))
        tilt=2*math.asin(min(1.,math.hypot(*sample.state.orientation[1:3])))
        reward=(1.+math.exp(-(tilt/.10)**2)+math.exp(-position_error/.0025)
                +math.exp(-foot_error/.001)-.15*float(np.mean((np.asarray(action)-desired)**2))
                -.05*float(np.mean((np.asarray(action)-self.previous)**2)))
        for i,contact in enumerate((sample.state.foot_contact.left,sample.state.foot_contact.right)):
            height=min(physics.data.geom_xpos[g,2]-physics.model.geom_size[g,0] for g in self.foot_ids[i])
            flying=not contact and height>.005
            self.flight[i]+=int(flying)
            self.lifts[i]+=int(flying and not self.was_flying[i])
            self.was_flying[i]=flying
            if feet[i,2]-self.reference['feet'][0,i,2]>.01:
                reward+=1.5*float(flying)
            else:
                reward+=.5*float(contact)
        terminated=self.failure is not None
        truncated=self.decisions>=self.horizon and not terminated
        self.done=terminated or truncated
        if terminated:reward=-40.
        self.previous=np.asarray(action,dtype=np.float32)
        info={'failure':self.failure,'steps':physics.steps,'energy_j':self.energy,'peak_speed':self.peak_speed,
              'max_tilt':self.max_tilt,'flight_decisions':self.flight.copy(),'lift_events':self.lifts.copy()}
        return self.observe(),reward,terminated,truncated,info
