"""Fixed locomotion skill target limiter. The existing Guardian still authorizes every tick."""
from core.guardian.safety import MAX_TARGET_SPEED
from core.spinal_cord.standing import StandingSpinalCord
from core.locomotion.protocol import AXES, MotionCommand, MotionCorrection

class MotionSpinalCord(StandingSpinalCord):
    def __init__(self, stand_targets, joint_names, limits):
        super().__init__(stand_targets,joint_names)
        self.motion_axes=tuple(joint_names.index(name) for name in AXES)
        self.limits=limits

    def select_motion(self, command, state):
        command=MotionCommand.model_validate(command)
        if self.action=='emergency_stop':
            raise ValueError('emergency stop is latched')
        if command.sequence_id<=self.sequence_id:
            raise ValueError('sequence_id must increase within the episode')
        self.action=command.action
        self.sequence_id=command.sequence_id
        self._desired=self._stand_targets

    def propose_corrected(self, previous, timestep, correction):
        if self.action=='stand':
            return super().propose_corrected(previous,timestep,correction)
        if self.action not in ('step_in_place','walk_forward','walk_backward','turn_left','turn_right'):
            raise ValueError('motion correction requires an active locomotion skill')
        correction=MotionCorrection.model_validate(correction)
        desired=list(self._stand_targets)
        for axis,value in zip(self.motion_axes,correction.offsets(),strict=True):
            lo,hi=self.limits[axis].target_rad
            if self.limits[axis].name.endswith("knee_joint"):lo=max(0.,lo)
            desired[axis]=max(lo,min(hi,desired[axis]+value))
        delta=MAX_TARGET_SPEED*timestep
        return tuple(max(old-delta,min(target,old+delta)) for old,target in zip(previous,desired,strict=True))

    def propose(self, previous, timestep):
        if self.action not in ('stand','stop','emergency_stop'):
            raise ValueError('locomotion requires a fresh neural correction')
        return super().propose(previous,timestep)
