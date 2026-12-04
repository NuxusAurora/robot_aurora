"""Local G1 physics with the upstream stand keyframe and no learned policy."""

import math

import mujoco
import numpy as np

from core.interfaces.robot_state import TelemetrySample
from simulation.robot import G1Robot, SCENE
from simulation.sensors import read_sample


class MujocoEnv:
    def __init__(self, episode_id: str, lift_m: float = 0.0):
        self.episode_id = episode_id
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.robot = G1Robot(self.model)
        self.reset(lift_m)

    def reset(self, lift_m: float = 0.0) -> None:
        if not math.isfinite(lift_m) or lift_m < 0:
            raise ValueError("initial lift must be finite and nonnegative")
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.robot.stand_key)
        self.data.qpos[self.robot.base_qpos + 2] += lift_m
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)
        self._check_physics()

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        # mj_step integrates qpos/qvel last. Refresh contacts, body frames and IMUs
        # at the new simulation timestamp before sampling or drawing that state.
        mujoco.mj_forward(self.model, self.data)
        self._check_physics()

    def _check_physics(self) -> None:
        d = self.data
        if not math.isclose(d.time, self.steps * self.model.opt.timestep, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError(f"physics time mismatch at step {self.steps}")
        if np.any(d.warning.number):
            raise RuntimeError(f"MuJoCo warning at step {self.steps}: {d.warning.number.tolist()}")
        if not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.qacc, d.ctrl, d.sensordata)):
            raise FloatingPointError(f"nonfinite physics at step {self.steps}")

    def sample(self) -> TelemetrySample:
        return read_sample(self.model, self.data, self.robot, self.episode_id, self.steps)
