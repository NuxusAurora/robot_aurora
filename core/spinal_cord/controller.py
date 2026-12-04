"""Fixed action selection and bounded joint targets for one episode."""

from math import isfinite

from core.guardian.safety import MAX_TARGET_SPEED
from core.interfaces.robot_state import RobotState
from core.interfaces.spinal_command import SpinalCommand


class SpinalCord:
    def __init__(self, stand_targets: tuple[float, ...]):
        self._stand_targets = stand_targets
        self._desired = stand_targets
        self.action = "stop"
        self.sequence_id = 0

    def emergency_stop(self, sequence_id: int = 0) -> None:
        self.action = "emergency_stop"
        self.sequence_id = max(self.sequence_id, sequence_id)

    def select(self, command: SpinalCommand, state: RobotState) -> None:
        if command.action == "emergency_stop":
            self.emergency_stop(command.sequence_id)
            return
        if self.action == "emergency_stop":
            raise ValueError("emergency stop is latched")
        if command.sequence_id <= self.sequence_id:
            raise ValueError("sequence_id must increase within the episode")
        self._desired = self._stand_targets if command.action == "stand" else state.joint_position
        self.sequence_id = command.sequence_id
        self.action = command.action

    def propose(self, previous: tuple[float, ...], timestep: float) -> tuple[float, ...]:
        if self.action == "emergency_stop":
            raise ValueError("emergency stop is latched")
        if not all(map(isfinite, self._desired)):
            raise ValueError("nonfinite fixed action target")
        delta = MAX_TARGET_SPEED * timestep
        return tuple(max(old - delta, min(target, old + delta))
                     for old, target in zip(previous, self._desired, strict=True))
