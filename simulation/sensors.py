"""Read synchronized engine state, raw IMUs and load-bearing sole contacts."""

import mujoco
import numpy as np

from core.interfaces.robot_state import FootContact, FootLoads, IMUReading, RobotState, TelemetrySample
from simulation.robot import G1Robot

CONTACT_THRESHOLD_N = 1e-6


def foot_loads(model: mujoco.MjModel, data: mujoco.MjData, robot: G1Robot) -> FootLoads:
    loads = {"left": 0.0, "right": 0.0}
    wrench = np.empty(6)
    for index, contact in enumerate(data.contact):
        a, b = contact.geom
        if contact.efc_address < 0 or robot.floor not in (a, b):
            continue
        side = robot.foot_geoms.get(b if a == robot.floor else a)
        if side is not None:
            mujoco.mj_contactForce(model, data, index, wrench)
            loads[side] += float(wrench[0])  # normal component in the contact frame
    return FootLoads(**loads)


def read_imu(data: mujoco.MjData, location: str) -> IMUReading:
    return IMUReading(
        angular_velocity=tuple(data.sensor(f"imu-{location}-angular-velocity").data.tolist()),
        acceleration=tuple(data.sensor(f"imu-{location}-linear-acceleration").data.tolist()),
    )


def read_sample(model: mujoco.MjModel, data: mujoco.MjData, robot: G1Robot,
                episode_id: str, step: int) -> TelemetrySample:
    loads = foot_loads(model, data, robot)
    twist = np.empty(6)
    # XBODY is the body frame origin. BODY would use the inertial frame instead.
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, robot.pelvis, twist, 0)
    state = RobotState(
        timestamp=float(data.time),
        orientation=tuple(data.xquat[robot.pelvis].tolist()),
        angular_velocity=tuple(twist[:3].tolist()),
        linear_velocity=tuple(twist[3:].tolist()),
        joint_position=tuple(data.qpos[robot.qpos_indices].tolist()),
        joint_velocity=tuple(data.qvel[robot.dof_indices].tolist()),
        foot_contact=FootContact(left=loads.left > CONTACT_THRESHOLD_N,
                                right=loads.right > CONTACT_THRESHOLD_N),
        base_height=float(data.xpos[robot.pelvis, 2]),
        terrain_normal=tuple(data.geom_xmat[robot.floor].reshape(3, 3)[:, 2].tolist()),
        episode_id=episode_id,
    )
    return TelemetrySample(step=step, state=state, pelvis_imu=read_imu(data, "pelvis"),
                           torso_imu=read_imu(data, "torso"), foot_normal_force_n=loads)
