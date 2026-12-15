"""Fixed locomotion skill target limiter. The existing Guardian still authorizes every tick."""
from core.guardian.safety import MAX_TARGET_SPEED
from core.interfaces.robot_state import RobotState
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
        if command.action == 'settle_from_step' and self.action != 'step_in_place':
            raise ValueError('settling requires an active step_in_place command')
        self.action=command.action
        self.sequence_id=command.sequence_id
        self._desired=self._stand_targets

    def propose_corrected(self, previous, timestep, correction):
        if self.action=='stand':
            return super().propose_corrected(previous,timestep,correction)
        if self.action not in ('step_in_place','walk_forward','walk_backward','turn_left','turn_right','settle_from_step',
                               'step_left','step_right','jump_in_place'):
            raise ValueError('motion correction requires an active locomotion skill')
        correction=MotionCorrection.model_validate(correction)
        desired=list(self._stand_targets)
        for axis,value in zip(self.motion_axes,correction.offsets(),strict=True):
            lo,hi=self.limits[axis].target_rad
            if self.limits[axis].name.endswith("knee_joint"):lo=max(0.,lo)
            desired[axis]=max(lo,min(hi,desired[axis]+value))
        delta=MAX_TARGET_SPEED*timestep
        return tuple(max(old-delta,min(target,old+delta)) for old,target in zip(previous,desired,strict=True))

    def propose_jump(self, previous, timestep, correction, state: RobotState):
        """Keep jump targets reachable and make room for motion before the next update."""
        targets = self.propose_corrected(previous, timestep, correction)
        delta = MAX_TARGET_SPEED * timestep
        corrected = []
        for old, target, q, velocity, limit in zip(
            previous, targets, state.joint_position, state.joint_velocity, self.limits, strict=True
        ):
            target_low, target_high = limit.target_rad
            if limit.name.endswith("knee_joint"):
                target_low = max(0., target_low)
            # Invert the position servo relation at the measured position and speed.
            # Leave room for floating-point roundoff at either effort endpoint.
            offset = limit.damping * velocity
            torque_low, torque_high = limit.torque_nm
            effort_low = q + (torque_low + offset + 1e-8) / limit.stiffness
            effort_high = q + (torque_high + offset - 1e-8) / limit.stiffness
            low = max(old - delta, target_low, effort_low)
            high = min(old + delta, target_high, effort_high)
            if low > high:
                corrected.append(target)  # The independent Guardian decides whether to veto.
                continue
            # Anticipate up to four physics ticks of travel at the measured speed.
            # If that interval cannot be reached yet, move toward it within this tick's limits.
            travel = velocity * (4 * timestep)
            predicted_low = effort_low + max(0., travel)
            predicted_high = effort_high + min(0., travel)
            if predicted_low <= predicted_high:
                target = max(predicted_low, min(target, predicted_high))
            corrected.append(max(low, min(target, high)))
        return tuple(corrected)

    def propose(self, previous, timestep):
        if self.action not in ('stand','stop','emergency_stop'):
            raise ValueError('locomotion requires a fresh neural correction')
        return super().propose(previous,timestep)
