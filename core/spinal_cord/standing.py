"""Fixed standing skill that accepts relative ankle corrections from the cerebellum."""

from core.cerebellum.protocol import ANKLES, StandCorrection
from core.guardian.safety import MAX_TARGET_SPEED
from core.spinal_cord.controller import SpinalCord


class StandingSpinalCord(SpinalCord):
    def __init__(self, stand_targets: tuple[float, ...], joint_names: tuple[str, ...]):
        super().__init__(stand_targets)
        self._ankles = tuple(joint_names.index(name) for name in ANKLES)

    def propose_corrected(self, previous: tuple[float, ...], timestep: float,
                          correction: StandCorrection) -> tuple[float, ...]:
        if self.action != "stand":
            raise ValueError("neural corrections require an active stand command")
        correction = StandCorrection.model_validate(correction)
        targets = list(self.propose(previous, timestep))
        delta = MAX_TARGET_SPEED * timestep
        for axis, offset in zip(self._ankles, correction.joint_offset, strict=True):
            desired = self._stand_targets[axis] + offset
            targets[axis] = max(previous[axis] - delta, min(desired, previous[axis] + delta))
        return tuple(targets)
