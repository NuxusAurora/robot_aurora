"""Local G1 physics with a fixed action library and an independent actuation check."""

import math
from contextlib import contextmanager
from threading import RLock

import mujoco
import numpy as np

from core.cerebellum.protocol import StandCorrection
from core.guardian.safety import Guardian, SafetyTrip
from core.interfaces.robot_state import TelemetrySample
from core.interfaces.spinal_command import SpinalCommand, command_adapter
from core.spinal_cord.standing import StandingSpinalCord
from simulation.robot import G1Robot, SCENE
from simulation.sensors import read_sample

ACTUATION = int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
SAFETY_FLAGS = ACTUATION | int(mujoco.mjtDisableBit.mjDSBL_LIMIT) | int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)


class MujocoEnv:
    def __init__(self, episode_id: str, lift_m: float = 0.0):
        self._lock = RLock()
        self.episode_id = episode_id
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.robot = G1Robot(self.model)
        self._timestep = self.model.opt.timestep
        self.reset(lift_m)

    def reset(self, lift_m: float = 0.0, *, roll_rad: float = 0., pitch_rad: float = 0.) -> None:
        if not math.isfinite(lift_m) or lift_m < 0:
            raise ValueError("initial lift must be finite and nonnegative")
        if not math.isfinite(roll_rad) or not math.isfinite(pitch_rad):
            raise ValueError("initial pelvis angles must be finite")
        with self._lock:
            self.guardian = Guardian(self.robot.limits, self._timestep)
            key = self.robot.stand_key
            self._applied = tuple(self.model.key_ctrl[key].tolist())
            self.spinal = StandingSpinalCord(self._applied, tuple(j["name"] for j in self.robot.joints))
            self.steps = 0
            self.last_verified_sample: TelemetrySample | None = None
            with self._guarded():
                self.model.opt.disableflags &= ~ACTUATION
                mujoco.mj_resetDataKeyframe(self.model, self.data, key)
                self.data.qpos[self.robot.base_qpos + 2] += lift_m
                if roll_rad or pitch_rad:
                    cr, sr = math.cos(roll_rad/2), math.sin(roll_rad/2)
                    cp, sp = math.cos(pitch_rad/2), math.sin(pitch_rad/2)
                    start = self.robot.base_qpos + 3
                    self.data.qpos[start:start+4] = (cp*cr, cp*sr, sp*cr, -sp*sr)
                mujoco.mj_forward(self.model, self.data)
                sample = self._feedback()
                self.guardian.authorize(0, sample.state, self._torque(), self._applied, self._applied)
                self.last_verified_sample = sample

    def _halt(self, reason: str, sequence_id: int = 0) -> None:
        self.guardian.latch(reason)
        self.model.opt.disableflags |= ACTUATION
        # With actuation disabled, MuJoCo clears actuator forces without integrating.
        mujoco.mj_fwdActuation(self.model, self.data)
        self.spinal.emergency_stop(sequence_id)

    @contextmanager
    def _guarded(self):
        try:
            self.guardian.check_clock(self.steps)
            yield
        except Exception as error:
            self._halt(str(error) or type(error).__name__)
            if isinstance(error, SafetyTrip):
                raise
            raise SafetyTrip(self.guardian.stop_reason) from error

    def submit(self, command: SpinalCommand | dict) -> None:
        command = command_adapter.validate_python(command)
        with self._lock:
            if command.action == "emergency_stop":
                self._halt("emergency_stop requested", command.sequence_id)
                return
            with self._guarded():
                state = self._feedback().state
                self.guardian.check_feedback(state, self._torque())
            # A rejected sequence leaves the previous action and watchdog intact.
            self.spinal.select(command, state)
            self.guardian.watch(command, self.steps)

    def control_status(self) -> dict:
        with self._lock:
            return {"action": self.spinal.action, "sequence_id": self.spinal.sequence_id,
                    "deadline_step": self.guardian.deadline_step, "stop_reason": self.guardian.stop_reason,
                    "actuation_enabled": not bool(self.model.opt.disableflags & ACTUATION),
                    "max_abs_actuator_torque_nm": float(np.max(np.abs(self.data.actuator_force)))}

    def _propose_targets(self, state, correction):
        if correction is None:
            return self.spinal.propose(self._applied, self.guardian.timestep)
        return self.spinal.propose_corrected(self._applied, self.guardian.timestep, correction)

    def step(self, *, correction: StandCorrection | None = None) -> None:
        with self._lock, self._guarded():
            state = self._feedback().state
            targets = tuple(self._propose_targets(state, correction))
            self.guardian.authorize(self.steps, state, self._torque(), self._applied, targets)
            self.data.ctrl[:] = targets
            self._applied = targets
            mujoco.mj_step(self.model, self.data)
            self.steps += 1
            # Align contacts, frames and IMUs with the newly integrated state.
            mujoco.mj_forward(self.model, self.data)
            sample = self._feedback()
            self.guardian.check_feedback(sample.state, self._torque())
            self.last_verified_sample = sample

    def _torque(self) -> tuple[float, ...]:
        return tuple(self.data.actuator_force.tolist())

    def _feedback(self) -> TelemetrySample:
        d = self.data
        if self.model.opt.disableflags & SAFETY_FLAGS or self.model.opt.timestep != self.guardian.timestep:
            raise SafetyTrip("simulation actuation, limits or timestep changed")
        if not math.isclose(d.time, self.steps * self.guardian.timestep, rel_tol=1e-9, abs_tol=1e-12):
            raise SafetyTrip(f"physics time mismatch at step {self.steps}")
        if np.any(d.warning.number):
            raise SafetyTrip(f"MuJoCo warning at step {self.steps}: {d.warning.number.tolist()}")
        if not all(np.isfinite(x).all() for x in
                   (d.qpos, d.qvel, d.qacc, d.ctrl, d.sensordata, d.qfrc_applied, d.xfrc_applied)):
            raise SafetyTrip(f"nonfinite physics at step {self.steps}")
        if not np.array_equal(d.ctrl, self._applied):
            raise SafetyTrip("control was modified outside the fixed execution layer")
        return self.sample()

    def sample(self) -> TelemetrySample:
        with self._lock:
            return read_sample(self.model, self.data, self.robot, self.episode_id, self.steps)
