"""Validated SI-unit records shared by the simulator and telemetry reader."""

from math import hypot, isclose
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Vector3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Quaternion = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class FootContact(Record):
    left: bool
    right: bool


class RobotState(Record):
    timestamp: Nonnegative
    orientation: Quaternion  # pelvis frame in world coordinates, wxyz
    angular_velocity: Vector3  # world axes, rad/s
    linear_velocity: Vector3  # pelvis origin, world axes, m/s
    joint_position: tuple[FiniteFloat, ...]  # actuator order, rad
    joint_velocity: tuple[FiniteFloat, ...]  # same order, rad/s
    foot_contact: FootContact
    base_height: FiniteFloat
    terrain_normal: Vector3
    episode_id: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def check_dimensions(self) -> Self:
        if not self.joint_position or len(self.joint_position) != len(self.joint_velocity):
            raise ValueError("joint position and velocity must have the same nonzero length")
        for vector in (self.orientation, self.terrain_normal):
            if not isclose(hypot(*vector), 1.0, abs_tol=1e-6):
                raise ValueError("orientation and terrain normal must be unit vectors")
        return self


class IMUReading(Record):
    angular_velocity: Vector3  # site-local gyro, rad/s
    acceleration: Vector3  # site-local accelerometer (specific force), m/s²


class FootLoads(Record):
    left: Nonnegative
    right: Nonnegative


class TelemetrySample(Record):
    step: Annotated[int, Field(ge=0)]
    state: RobotState
    pelvis_imu: IMUReading
    torso_imu: IMUReading
    foot_normal_force_n: FootLoads
