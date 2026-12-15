"""Deterministic safety checks for the pinned position-servo simulation."""

from math import isfinite
from typing import Annotated, Self

from pydantic import Field, FiniteFloat, model_validator

from core.interfaces.robot_state import Record, RobotState
from core.interfaces.spinal_command import SpinalCommand

# Position target slew for the fixed simulation skills, in rad/s.
MAX_TARGET_SPEED = 1.0


class JointLimits(Record):
    name: str
    position_rad: tuple[FiniteFloat, FiniteFloat]
    target_rad: tuple[FiniteFloat, FiniteFloat]
    velocity_rad_s: Annotated[FiniteFloat, Field(gt=0)]
    torque_nm: tuple[FiniteFloat, FiniteFloat]
    stiffness: Annotated[FiniteFloat, Field(gt=0)]
    damping: Annotated[FiniteFloat, Field(ge=0)]

    @model_validator(mode="after")
    def check_ranges(self) -> Self:
        lo, hi = self.position_rad
        if not lo <= self.target_rad[0] < self.target_rad[1] <= hi:
            raise ValueError("target interval must fit inside the joint interval")
        if not self.torque_nm[0] < 0 < self.torque_nm[1]:
            raise ValueError("torque interval must include zero")
        return self


class SafetyTrip(RuntimeError):
    """The simulation must disable actuation and stop stepping."""


class Guardian:
    def __init__(self, limits: tuple[JointLimits, ...], timestep: float):
        if not limits or not isfinite(timestep) or timestep <= 0:
            raise ValueError("expected joint limits and a finite, positive timestep")
        self.limits = limits
        self.timestep = timestep
        self._deadline_step: int | None = None
        self._stop_reason: str | None = None

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def deadline_step(self) -> int | None:
        return self._deadline_step

    def watch(self, command: SpinalCommand, step: int) -> None:
        if command.action == "emergency_stop":
            self.latch("emergency_stop requested")
            return
        self.check_clock(step)
        self._deadline_step = step + command.parameters.timeout_steps if command.action == "stand" else None

    def latch(self, reason: str) -> None:
        if self.stop_reason is None:
            self._stop_reason = reason

    def veto(self, reason: str) -> None:
        self.latch(reason)
        raise SafetyTrip(self.stop_reason)

    def check_clock(self, step: int) -> None:
        if self.stop_reason is not None:
            raise SafetyTrip(self.stop_reason)
        if self.deadline_step is not None and step >= self.deadline_step:
            self.veto(f"stand timeout at step {self.deadline_step}")

    def check_feedback(self, state: RobotState, torque_nm: tuple[float, ...]) -> None:
        n = len(self.limits)
        if not len(state.joint_position) == len(state.joint_velocity) == len(torque_nm) == n:
            self.veto("joint feedback dimension mismatch")
        for limit, q, v, torque in zip(self.limits, state.joint_position, state.joint_velocity, torque_nm):
            if not limit.position_rad[0] <= q <= limit.position_rad[1]:
                self.veto(f"joint position outside range: {limit.name}")
            if not -limit.velocity_rad_s <= v <= limit.velocity_rad_s:
                self.veto(f"joint velocity outside range: {limit.name}")
            if not limit.torque_nm[0] <= torque <= limit.torque_nm[1]:
                self.veto(f"measured torque outside range: {limit.name}")

    def authorize(self, step: int, state: RobotState, torque_nm: tuple[float, ...],
                  previous: tuple[float, ...], targets: tuple[float, ...]) -> None:
        self.check_clock(step)
        self.check_feedback(state, torque_nm)
        if len(targets) != len(self.limits) or len(previous) != len(self.limits):
            self.veto("joint target dimension mismatch")
        for limit, q, v, old, target in zip(self.limits, state.joint_position, state.joint_velocity,
                                            previous, targets):
            if not limit.target_rad[0] <= target <= limit.target_rad[1]:
                self.veto(f"joint target outside range: {limit.name}")
            if not abs(target - old) <= MAX_TARGET_SPEED * self.timestep + 1e-12:
                self.veto(f"target change exceeds rate limit: {limit.name}")
            # Demand of the unit-gear affine position servo, before MuJoCo's force clamp.
            demand = limit.stiffness * (target - q) - limit.damping * v
            if not limit.torque_nm[0] <= demand <= limit.torque_nm[1]:
                self.veto(f"requested torque outside range: {limit.name}")
