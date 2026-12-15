"""Search guarded MuJoCo rollouts of a symmetric triangular-basis jump policy."""
from copy import copy
import json, sys, os
from pathlib import Path
import numpy as np
import mujoco
sys.path.insert(0, os.getcwd())
from simulation.motion_env import MotionEnv
from core.locomotion.protocol import MotionCorrection, SCALE
from core.guardian.safety import SafetyTrip
from concurrent.futures import ProcessPoolExecutor

FILE = Path(__file__).parent
SEED = 71311
AXES = [0,3,4]
SCALE3 = SCALE[AXES]
engine=None

class Runner:
    def __init__(self, weights, prefix, seed):
        self.prefix=prefix
        self.seed=seed
        self.env=env=MotionEnv('jump-sampling',pitch_rad=np.random.default_rng(seed).uniform(-.001,.001))
        self.feet=list(env.robot.foot_geoms)
        self.sizes=env.model.geom_size[self.feet,0]
        self.aids=np.array([env.model.joint('left_'+j+'_joint').dofadr[0] for j in ('hip_pitch','knee','ankle_pitch')],int)
        for _ in range(250): env.step()
        env.submit_motion(dict(action='jump_in_place',sequence_id=1,timeout_steps=1001))
        self.origin=env.data.xpos[env.robot.pelvis,:2].copy()
        self.foot_origin=env.data.geom_xpos[self.feet,:2].copy()
        self.height=env.model.key_qpos[env.robot.stand_key,2]
        for i in range(prefix):
            corr=self.correction(weights[i])
            for _ in range(10): env.step(correction=corr)
        self.guardian=copy(env.guardian)
        self.spinal=copy(env.spinal)
        self.applied=env._applied
        self.sample=env.last_verified_sample
        self.data=mujoco.MjData(env.model)
        mujoco.mj_copyData(self.data,env.model,env.data)

    @staticmethod
    def correction(w):
        h,k,a=w/SCALE3
        return MotionCorrection.from_array(np.array([h,0,0,k,a,0]*2))

    def restore(self):
        e=self.env
        # Each experiment branches from the same guarded simulation history.
        e.reset(pitch_rad=np.random.default_rng(self.seed).uniform(-.001,.001))
        mujoco.mj_copyData(e.data,e.model,self.data)
        e.guardian=copy(self.guardian)
        e.spinal=copy(self.spinal)
        e._applied=self.applied
        e.last_verified_sample=self.sample
        e.steps=250+self.prefix*10

    def run(self,w,end=2250,trace=False):
        self.restore()
        e=self.env; d=e.data
        peak=flight_peak=dx=0.
        longest=streak=flights=quiet=0
        contact_tick = takeoff_tick = None
        correct=False; initial_contact=None; fail=None; cvel=cpitch=horizontal=0.
        cpre=np.zeros(3); lastz=None; last_qv=None
        maxv=0.; loadpeak=0.; rows=[]
        postdx=0.; max_drift=0.; raw_clearance=-1.
        launch_vx=launch_pitch=land_vz=0.
        try:
            for tick in range(e.steps,end):
                if tick==1250: e.submit(dict(action='stop',sequence_id=2))
                if tick<1250:
                    if (tick-250)%10==0:
                        corr=self.correction(w[(tick-250)//10])
                    e.step(correction=corr)
                else:
                    e.step()
                s=e.last_verified_sample.state
                f=e.last_verified_sample.foot_normal_force_n
                pos=d.geom_xpos[self.feet]
                diff=pos[:,:2]-self.foot_origin
                dx=max(np.linalg.norm(d.xpos[e.robot.pelvis,:2]-self.origin),np.sqrt(np.max(np.sum(diff*diff,axis=1))))
                max_drift=max(max_drift,dx)
                z=pos[:,2]-self.sizes
                minz=float(np.min(z))
                raw_clearance=max(raw_clearance,minz)
                both=s.foot_contact.left and s.foot_contact.right
                air=not (s.foot_contact.left or s.foot_contact.right)
                if air and minz>.001:
                    streak+=1
                    flight_peak=max(minz,flight_peak)
                    if streak==10:
                        flights+=1
                        if takeoff_tick is None:
                            takeoff_tick=tick-9
                            launch_vx=s.linear_velocity[0]
                            launch_pitch=2*s.orientation[2]
                    if streak>=10:peak=max(peak,flight_peak)
                    longest=max(longest,streak)
                else:
                    streak=0;flight_peak=0.
                if contact_tick is not None and not both:
                    correct=True
                if contact_tick is None and flights and both:
                    contact_tick=tick
                    cvel=float((np.min(lastz)-minz)/.002) if lastz is not None else 0.
                    cpitch=float(np.max(z)-minz)
                    horizontal=s.linear_velocity[0]
                    land_vz=s.linear_velocity[2]
                    cpre=last_qv if last_qv is not None else cpre
                if contact_tick is not None:
                    postdx=max(postdx,dx)
                if tick>=1250:
                    stable=(both and s.base_height>=self.height-.04 and
                            np.linalg.norm(s.linear_velocity)<.05 and np.linalg.norm(s.angular_velocity)<.15 and abs(s.orientation[0])>.995)
                    quiet=quiet+1 if stable else 0
                if trace:
                    rows.append([tick, float(d.qpos[0]),float(d.qpos[2]),float(d.qpos[5]),
                                 *d.qvel[:3].tolist(), *d.qvel[self.aids].tolist(),
                                 float(minz),float(np.max(z)),float(dx),float(f.left+f.right),
                                 *np.array(e._applied)[AXES].tolist(),*d.qpos[[7,10,11]].tolist(),
                                 float(np.max(np.abs(d.qvel[6:]))),float(d.qvel[4]),float(both),
                                 float(np.linalg.norm(s.linear_velocity)),float(np.linalg.norm(s.angular_velocity))])
                lastz=z
                last_qv=d.qvel[self.aids].copy()
                maxv=max(maxv,float(np.max(np.abs(d.qvel[6:]))))
                if flights:loadpeak=max(loadpeak,f.left+f.right)
                if dx>.065 and not trace:break
        except SafetyTrip as ex:fail=str(ex)
        badv=float(np.max(np.abs(d.qvel[6:])))
        mujoco.mj_subtreeVel(e.model,d)
        return dict(steps=e.steps, peak=peak, flight=longest, flights=flights, contact=contact_tick, takeoff=takeoff_tick,
                    post=0 if contact_tick is None else e.steps-contact_tick, corrective=correct, quiet=quiet, drift=float(max_drift),
                    trip=fail, maxv=maxv, end_speed=badv, land_v=cvel, foot_angle=cpitch, vx=horizontal, pre=cpre.tolist(),
                    raw=raw_clearance, launch_vx=launch_vx, launch_pitch=launch_pitch, land_vz=land_vz,
                    final_x=float(d.qpos[0]),final_vx=float(d.qvel[0]),final_pitch=float(2*d.qpos[5]),final_omega=float(d.qvel[4]),
                    com_x=float(d.subtree_com[0,0]),com_vx=float(d.subtree_linvel[0,0]),
                    foot_x=float(np.mean(d.geom_xpos[self.feet,0])), rows=rows)

def init(anchor,prefix,seed):
    global engine
    engine=Runner(anchor,prefix,seed)

def worker(args):
    weights,end=args
    return engine.run(weights,end)
