"""Observation layout and four bounded standing corrections for the pinned G1."""

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, FiniteFloat

from core.interfaces.robot_state import Record, TelemetrySample, Vector3

ANKLES = ("left_ankle_pitch_joint", "left_ankle_roll_joint",
          "right_ankle_pitch_joint", "right_ankle_roll_joint")
OFFSET_LIMIT_RAD = 0.04
POLICY_PERIOD = 10  # physics ticks at 500 Hz per 50 Hz policy decision
OBS_SIZE = 92
SCHEMA = "g1-standing-v1"
Offset = Annotated[FiniteFloat, Field(ge=-OFFSET_LIMIT_RAD, le=OFFSET_LIMIT_RAD)]


class StandCorrection(Record):
    model_config = ConfigDict(revalidate_instances="always")
    joint_offset: tuple[Offset, Offset, Offset, Offset]
    posture_correction: None = None
    foot_placement_offset: None = None
    confidence: None = None

    @classmethod
    def from_unit(cls, action) -> "StandCorrection":
        values = np.asarray(action)
        if (values.shape != (4,) or values.dtype.kind not in "fi"
                or not np.isfinite(values).all() or (np.abs(values) > 1).any()):
            raise ValueError("expected four finite policy actions in [-1, 1]")
        return cls(joint_offset=tuple(float(x) * OFFSET_LIMIT_RAD for x in values))


ZERO = StandCorrection(joint_offset=(0., 0., 0., 0.))


class StandObservation(Record):
    values: Annotated[tuple[FiniteFloat, ...], Field(min_length=OBS_SIZE, max_length=OBS_SIZE)]

    @classmethod
    def from_sample(cls, sample: TelemetrySample, previous: StandCorrection = ZERO,
                    target_velocity: Vector3 = (0., 0., 0.)) -> "StandObservation":
        s = sample.state
        if len(s.joint_position) != 29:
            raise ValueError("expected pinned G1 actuator order with 29 joints")
        w, x, y, z = s.orientation
        sign = -1 if w < 0 else 1
        values = [sign*w, sign*20*x, sign*20*y, sign*z, *s.angular_velocity, *s.linear_velocity,
                  10*(s.base_height - .79), *s.joint_position, *s.joint_velocity]
        for imu in (sample.pelvis_imu, sample.torso_imu):
            values.extend(imu.angular_velocity)
            values.extend(a/9.81 for a in imu.acceleration)
        values.extend((float(s.foot_contact.left), float(s.foot_contact.right),
                       sample.foot_normal_force_n.left / 327., sample.foot_normal_force_n.right / 327.))
        values.extend(target_velocity)
        values.extend(a / OFFSET_LIMIT_RAD for a in previous.joint_offset)
        return cls(values=tuple(values))
