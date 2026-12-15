"""Opt-in locomotion execution; legacy environment and Guardian remain unchanged."""
from core.locomotion.protocol import MotionCommand
from core.locomotion.spinal import MotionSpinalCord
from simulation.mujoco_env import MujocoEnv
from simulation.terrains.catalog import Terrain,TerrainSpec
from simulation.robot import G1Robot
from core.interfaces.robot_state import FootContact,FootLoads
import mujoco
import numpy as np
import math
from threading import RLock

class MotionEnv(MujocoEnv):
    def __init__(self,episode_id,terrain=TerrainSpec(),*,roll_rad=0.,pitch_rad=0.):
        self._lock=RLock()
        self.episode_id=episode_id
        self.terrain=Terrain(terrain)
        self.model=self.terrain.compile()
        self.data=mujoco.MjData(self.model)
        self.robot=G1Robot(self.model)
        self.ground={self.robot.floor}|{self.model.geom(f'terrain_{i}').id for i in range(len(self.terrain.boxes))}
        self._timestep=self.model.opt.timestep
        self.reset(roll_rad=roll_rad,pitch_rad=pitch_rad)

    def sample(self):
        sample=super().sample()
        if len(self.ground)==1:return sample
        loads={'left':0.,'right':0.}
        wrench=np.empty(6)
        for index,contact in enumerate(self.data.contact):
            a,b=map(int,contact.geom)
            if contact.efc_address<0 or abs(contact.frame[2])<.5:continue
            side=self.robot.foot_geoms.get(b if a in self.ground else a if b in self.ground else -1)
            if side is not None:
                mujoco.mj_contactForce(self.model,self.data,index,wrench)
                loads[side]+=float(wrench[0])
        foot=FootLoads(**loads)
        state=sample.state.model_copy(update={'foot_contact':FootContact(left=foot.left>1e-6,right=foot.right>1e-6)})
        return sample.model_copy(update={'state':state,'foot_normal_force_n':foot})

    def reset(self,lift_m=0.,*,roll_rad=0.,pitch_rad=0.):
        # Perturbations are relative to the slope frame, rather than replacing it.
        if self.terrain.spec.kind=='slope':
            if not math.isfinite(roll_rad) or not math.isfinite(pitch_rad):
                raise ValueError('initial pelvis angles must be finite')
            pitch_rad-=math.radians(self.terrain.spec.slope_deg)
            cr,sr=math.cos(roll_rad/2),math.sin(roll_rad/2)
            cp,sp=math.cos(pitch_rad/2),math.sin(pitch_rad/2)
            with self._lock:
                # Use the keyframe path even when the composed angle is exactly
                # zero; the legacy reset intentionally skips zero perturbations.
                key=self.robot.stand_key
                original=self.model.key_qpos[key,3:7].copy()
                try:
                    self.model.key_qpos[key,3:7]=(cp*cr,cp*sr,sp*cr,-sp*sr)
                    super().reset(lift_m)
                finally:
                    self.model.key_qpos[key,3:7]=original
        else:
            super().reset(lift_m,roll_rad=roll_rad,pitch_rad=pitch_rad)
        self.spinal=MotionSpinalCord(self._applied,tuple(j['name'] for j in self.robot.joints),self.robot.limits)

    def submit_motion(self,command):
        command=MotionCommand.model_validate(command)
        with self._lock:
            with self._guarded():
                state=self._feedback().state
                self.guardian.check_feedback(state,self._torque())
            self.spinal.select_motion(command,state)
            # Only reuse the existing timed watchdog envelope. The actual skill name stays explicit.
            from core.interfaces.spinal_command import StandCommand,StandParameters
            self.guardian.watch(StandCommand(action='stand',sequence_id=command.sequence_id,
                                parameters=StandParameters(timeout_steps=command.timeout_steps)),self.steps)

    def _propose_targets(self, state, correction):
        if self.spinal.action == 'jump_in_place' and correction is not None:
            return self.spinal.propose_jump(self._applied, self.guardian.timestep, correction, state)
        return super()._propose_targets(state, correction)
