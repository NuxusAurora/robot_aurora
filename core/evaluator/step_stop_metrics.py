"""Independent physical measurements for stepping-to-stop qualification and supervision."""
import math

from core.guardian.safety import SafetyTrip

TICK_S = .002
HANDOFF_TICKS = 1000
HOLD_TICKS = 1000
FINAL_WINDOW_TICKS = 500
# Keep the published walking and stepping-to-stop qualification criterion.
MAX_RELEASE_JOINT_SPEED_RAD_S = 2.0


def support_at_request(env):
    contacts = env.last_verified_sample.state.foot_contact
    heights = {side: min(float(env.data.geom_xpos[g, 2] - env.model.geom_size[g, 0])
                         for g, name in env.robot.foot_geoms.items() if name == side)
               for side in ('left', 'right')}
    if contacts.left and contacts.right:
        support = 'double'
    elif contacts.left and not contacts.right and heights['right'] >= .005:
        support = 'right_airborne'
    elif contacts.right and not contacts.left and heights['left'] >= .005:
        support = 'left_airborne'
    else:
        support = 'other'
    return dict(support=support, contact=contacts.model_dump(), clearance_m=heights)


class Measurements:
    def __init__(self):
        self.min_height = math.inf
        self.max_tilt = self.max_joint_speed = 0.
        self.capture_xy = None
        self.hold_ticks = self.contact_ticks = self.final_ticks = 0
        self.drift = self.final_linear = self.final_angular = self.final_joint = self.final_tilt = 0.

    def observe(self, env):
        s = env.last_verified_sample.state
        tilt = 2 * math.asin(min(1., math.hypot(*s.orientation[1:3])))
        joint = max(map(abs, s.joint_velocity))
        self.min_height = min(self.min_height, s.base_height)
        self.max_tilt = max(self.max_tilt, tilt)
        self.max_joint_speed = max(self.max_joint_speed, joint)
        if s.base_height < .69 or tilt > .30:
            env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id + 1))
            raise SafetyTrip('fall threshold crossed')
        if self.capture_xy is None:
            return
        if env.spinal.action != 'stop':
            raise RuntimeError('fixed stop left during hold')
        self.hold_ticks += 1
        self.contact_ticks += int(s.foot_contact.left and s.foot_contact.right)
        self.drift = max(self.drift, math.dist(env.data.qpos[:2], self.capture_xy))
        if self.hold_ticks > HOLD_TICKS - FINAL_WINDOW_TICKS:
            self.final_ticks += 1
            self.final_linear = max(self.final_linear, math.hypot(*s.linear_velocity))
            self.final_angular = max(self.final_angular, math.hypot(*s.angular_velocity))
            self.final_joint = max(self.final_joint, joint)
            self.final_tilt = max(self.final_tilt, tilt)

    def hold_failures(self):
        reasons = []
        if (self.hold_ticks, self.contact_ticks, self.final_ticks) != (HOLD_TICKS, HOLD_TICKS, FINAL_WINDOW_TICKS):
            reasons.append('incomplete fixed stop in double support')
        if self.drift > .015:
            reasons.append('hold displacement exceeds 0.015 m')
        if self.final_linear > .03 or self.final_angular > .10 or self.final_joint > .15 or self.final_tilt > .10:
            reasons.append('final second exceeds quiet standing limits')
        return reasons
