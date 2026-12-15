"""Independent, terrain-relative measurements for composed footstep tasks."""
import math

import numpy as np

from core.evaluator.step_stop_metrics import HOLD_TICKS, MAX_RELEASE_JOINT_SPEED_RAD_S, Measurements, TICK_S
from core.locomotion.footsteps import SIDES, other
from core.locomotion.pivot import local_xy


POLICY = 'g1-composed-footsteps-v1'
STRIDE_TOLERANCE = .007


class WalkMeasurements:
    def __init__(self, env, heading_rad=0.):
        self.heading_rad = heading_rad
        self.quiet = Measurements()
        self.quiet.min_height = env.last_verified_sample.state.base_height
        self.geoms = {s: [g for g, foot in env.robot.foot_geoms.items() if foot == s] for s in SIDES}
        self.phases = []
        self.current = None
        self.swing_clearance_m = 0.
        self.work = self.max_ground = 0.
        self.origin = None
        self.dx = self.dy = 0.

    def xy(self, env, side):
        return env.data.geom_xpos[self.geoms[side], :2].mean(axis=0)

    def start_step(self, env, side):
        self.side, self.support = side, other(side)
        if self.origin is None:
            self.origin = env.data.qpos[:2].copy()
        self.anchor = self.xy(env, self.support)
        self.start_x = local_xy(self.xy(env, side), self.heading_rad)[0]
        self.last_x = self.start_x
        self.air = None
        self.clear_ticks = 0
        self.current = dict(side=side, start_tick=env.steps, support_loss_ticks=0,
                            support_drift_m=0., flights=[], raw_contact_breaks=0,
                            min_height_m=env.last_verified_sample.state.base_height, peak_tilt_rad=0.)
        self.phases.append(self.current)

    def observe(self, env):
        self.quiet.observe(env)
        s = env.last_verified_sample.state
        self.work += float(np.abs(env.data.actuator_force * s.joint_velocity).sum()) * TICK_S
        if self.origin is not None:
            self.dx, self.dy = local_xy(env.data.qpos[:2] - self.origin, self.heading_rad)
        p = self.current
        if p is None:
            return
        p['min_height_m'] = min(p['min_height_m'], s.base_height)
        p['peak_tilt_rad'] = max(p['peak_tilt_rad'], 2 * math.asin(min(1., math.hypot(*s.orientation[1:3]))))
        support_xy = self.xy(env, self.support)
        p['support_drift_m'] = max(p['support_drift_m'], math.dist(support_xy, self.anchor))
        if not getattr(s.foot_contact, self.support):
            p['support_loss_ticks'] += 1
            p.setdefault('first_support_loss_tick', env.steps)
        swing_xy = self.xy(env, self.side)
        swing_x = local_xy(swing_xy, self.heading_rad)[0]
        self.swing_clearance_m = 0.
        if not getattr(s.foot_contact, self.side):
            if self.air is None:
                self.air = dict(takeoff_tick=env.steps, takeoff_x=self.last_x, peak_m=0., clear_ticks=0,
                                takeoff_xy_m=swing_xy.tolist())
                self.clear_ticks = 0
                p['raw_contact_breaks'] += 1
            ids = self.geoms[self.side]
            positions = env.data.geom_xpos[ids]
            heights = positions[:, 2] - env.model.geom_size[ids, 0]
            if env.terrain.spec.kind != 'flat':
                floor = [env.terrain.height(x, y) for x, y in positions[:, :2]]
                heights -= floor
                self.max_ground = max(self.max_ground, *floor)
            clear = float(heights.min())
            self.swing_clearance_m = clear
            self.clear_ticks = self.clear_ticks + 1 if clear >= .005 else 0
            self.air['clear_ticks'] = max(self.air['clear_ticks'], self.clear_ticks)
            self.air['peak_m'] = max(self.air['peak_m'], clear)
        elif self.air is not None:
            advance = self.last_x - self.air.pop('takeoff_x')
            self.air.update(land_tick=env.steps, airborne_dx_m=advance,
                            lead_m=local_xy(swing_xy - support_xy, self.heading_rad)[0],
                            landing_xy_m=swing_xy.tolist(), support_xy_m=support_xy.tolist(),
                            landing_pelvis_x_m=float(env.data.qpos[0]),
                            landing_orientation=list(s.orientation), landing_velocity_m_s=list(s.linear_velocity))
            p['flights'].append(self.air)
            self.air = None
        self.last_x = swing_x

    def end_step(self, env):
        self.current.update(end_tick=env.steps, ended_airborne=self.air is not None)
        self.current = None

    def capture(self, env):
        self.quiet.capture_xy = env.data.qpos[:2].copy()

    def report(self, env):
        q = self.quiet
        return dict(phases=self.phases, completed_ticks=env.steps, control=env.control_status(),
                    pelvis_dx_m=self.dx, pelvis_dy_m=self.dy, work_j=self.work, max_ground_m=self.max_ground,
                    hold_ticks=q.hold_ticks, double_support_ticks=q.contact_ticks, final_ticks=q.final_ticks,
                    hold_drift_m=q.drift, final_linear=q.final_linear, final_angular=q.final_angular,
                    final_joint=q.final_joint, final_tilt=q.final_tilt, min_height=q.min_height,
                    max_tilt=q.max_tilt, max_joint_speed=q.max_joint_speed)


def verdict(row, count, first, stride_m):
    reasons, leads = [], []
    if row.get('interrupted'):
        reasons.append('task interrupted')
    if row.get('requested_steps') != count or row.get('first_foot') != first:
        reasons.append('trial does not match the requested sequence')
    if row.get('failure'):
        reasons.append(row['failure'])
    side = first
    previous_end = None
    for i, p in enumerate(row['phases']):
        end = p.get('end_tick')
        if (end is None or end <= p['start_tick'] or previous_end is not None and p['start_tick'] != previous_end
                or any(not (p['start_tick'] <= f['takeoff_tick'] < f['land_tick'] <= (end or 0)
                    and 0 <= f['clear_ticks'] <= f['land_tick'] - f['takeoff_tick']) for f in p['flights'])):
            reasons.append(f'step {i+1} {side}: incomplete or inconsistent contact timeline')
        previous_end = end
        flights = [f for f in p['flights'] if f['peak_m'] >= .005 or abs(f['airborne_dx_m']) >= .015]
        if (p['side'] != side or p.get('ended_airborne', True) or len(flights) != 1
                or p['support_loss_ticks'] or p['support_drift_m'] > .015):
            reasons.append(f'step {i+1} {side}: lift, landing or support failed')
        elif flights[0]['clear_ticks'] < 50 or flights[0]['airborne_dx_m'] < .04:
            reasons.append(f'step {i+1} {side}: insufficient airborne travel')
        else:
            lead = flights[0]['lead_m']
            leads.append(lead)
            if abs(lead - stride_m) > STRIDE_TOLERANCE:
                reasons.append(f'step {i+1} {side}: landing {lead:.4f} m, requested {stride_m:.4f} m')
        side = other(side)
    if len(row['phases']) != count or len(leads) != count:
        reasons.append(f'confirmed {len(leads)} of {count} requested forward steps')
    if not (row['pelvis_dx_m'] >= (count - .5)*stride_m*.65 and abs(row['pelvis_dy_m']) <= .05):
        reasons.append('insufficient forward progress or excessive lateral drift')
    c = row['control']
    if (c['action'] != 'stop' or c['stop_reason'] is not None or not c['actuation_enabled']
            or previous_end is None or row['completed_ticks'] != previous_end + HOLD_TICKS
            or row['hold_ticks'] != HOLD_TICKS or row['double_support_ticks'] != HOLD_TICKS
            or row['final_ticks'] != 500 or row['hold_drift_m'] > .015 or row['final_linear'] > .03
            or row['final_angular'] > .10 or row['final_joint'] > .15 or row['final_tilt'] > .10):
        reasons.append('fixed stop or final quiet double support failed')
    if (row['max_tilt'] > .30 or row['min_height'] < .69 or not 0 <= row['work_j'] <= 100 * count
            or row['max_joint_speed'] > MAX_RELEASE_JOINT_SPEED_RAD_S):
        reasons.append('upright or mechanical work criterion failed')
    return reasons
