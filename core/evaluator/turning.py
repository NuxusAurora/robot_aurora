"""Measure signed yaw, support, and the physical handoff from turning to walking."""
import math

import numpy as np

from core.cerebellum.protocol import POLICY_PERIOD
from core.evaluator.walking import STRIDE_TOLERANCE, verdict as walk_verdict
from core.locomotion.footsteps import ankle, other
from core.locomotion.pivot import angle_delta, heading, local_xy


ANGLE_TOLERANCE_DEG = 4.
MAX_CENTER_DRIFT_M = .065
POLICY = 'g1-turn-then-walk-v1'


class TurnMeasurements:
    def __init__(self, env):
        self.start_tick = env.steps
        self.origin = env.data.qpos[:2].copy()
        self.center = self.foot_center(env)
        self.last_yaw = heading(env.last_verified_sample.state.orientation)
        self.signed_yaw = 0.
        self.trace = [[env.steps, self.last_yaw]]
        self.max_center_drift = self.work = 0.
        self.halves = []
        self.current = self.handoff = None
        self.settle_air_ticks = dict(left=0, right=0)
        self.longest_settle_flight = 0
        self.foot_geoms = {s: [i for i, name in env.robot.foot_geoms.items() if name == s] for s in ('left','right')}

    @staticmethod
    def foot_center(env):
        return (ankle(env, 'left')[:2] + ankle(env, 'right')[:2]) / 2

    def start_swing(self, env, side):
        self.current = dict(side=side, start_tick=env.steps, support_loss_ticks=0, max_clear_ticks=0)
        self.clear_ticks = 0

    def end_swing(self, env):
        self.current.update(end_tick=env.steps, landed=getattr(env.last_verified_sample.state.foot_contact,
                                                              self.current['side']))
        self.halves.append(self.current)
        self.current = None

    def observe(self, env):
        state = env.last_verified_sample.state
        yaw = heading(state.orientation)
        self.signed_yaw += angle_delta(yaw, self.last_yaw)
        self.last_yaw = yaw
        if env.steps % POLICY_PERIOD == 0:
            self.trace.append([env.steps, yaw])
        if self.handoff is not None:
            return
        self.max_center_drift = max(self.max_center_drift, math.dist(self.foot_center(env), self.center))
        self.work += float(np.abs(env.data.actuator_force * state.joint_velocity).sum()) * env.guardian.timestep
        swing = self.current
        if swing is None and self.halves:
            for side in self.settle_air_ticks:
                high = (not getattr(state.foot_contact, side) and
                        min(env.data.geom_xpos[i,2] - env.model.geom_size[i,0] for i in self.foot_geoms[side]) >= .005)
                self.settle_air_ticks[side] = self.settle_air_ticks[side]+1 if high else 0
                self.longest_settle_flight = max(self.longest_settle_flight, self.settle_air_ticks[side])
        if swing is not None:
            side = swing['side']
            if not getattr(state.foot_contact, other(side)):
                swing['support_loss_ticks'] += 1
                swing.setdefault('first_support_loss_tick', env.steps)
            high = (not getattr(state.foot_contact, side) and
                    min(env.data.geom_xpos[i,2] - env.model.geom_size[i,0] for i in self.foot_geoms[side]) >= .005)
            self.clear_ticks = self.clear_ticks + 1 if high else 0
            swing['max_clear_ticks'] = max(swing['max_clear_ticks'], self.clear_ticks)

    def finish(self, env, quiet_ticks):
        self.handoff = dict(tick=env.steps, heading_rad=self.last_yaw, signed_degrees=math.degrees(self.signed_yaw),
                            quiet_ticks=quiet_ticks, pelvis_displacement_m=math.dist(env.data.qpos[:2], self.origin))

    def report(self):
        return dict(start_tick=self.start_tick, yaw_samples=self.trace, handoff=self.handoff, swings=self.halves,
                    max_center_drift_m=self.max_center_drift, turn_work_j=self.work,
                    settle_flight_ticks=self.longest_settle_flight)


def verdict(row, degrees, steps, first, stride):
    reasons = walk_verdict(row, steps, first, stride)
    turn = row.get('turn')
    if not turn:
        return reasons + ['turn did not start']
    handoff = turn['handoff']
    if handoff is None or not row['phases']:
        return reasons + ['no measured handoff from turn to forward walking']
    ticks, yaws = np.asarray(turn['yaw_samples']).T
    indices = np.flatnonzero(ticks == handoff['tick'])
    if (len(indices) != 1 or ticks[0] != turn['start_tick'] or ticks[-1] != row['completed_ticks']
            or not np.all(np.diff(ticks) == POLICY_PERIOD) or not np.isfinite(yaws).all()):
        return reasons + ['incomplete independent yaw trace']
    i = indices[0]
    signed = np.degrees(np.unwrap(yaws) - yaws[0])
    if (row.get('requested_degrees') != degrees or abs(signed[i] - degrees) > ANGLE_TOLERANCE_DEG
            or abs(signed[i] - handoff['signed_degrees']) > .01
            or abs(angle_delta(yaws[i], handoff['heading_rad'])) > 1.e-6
            or np.min(np.sign(degrees)*signed[:i+1]) < -4
            or np.max(np.abs(signed[i:] - degrees)) > 6):
        reasons.append('signed turn or post-turn heading outside tolerance')
    halves = turn['swings']
    if (not halves or len(halves)%2 or halves[0]['start_tick'] != turn['start_tick']
            or any(h['end_tick'] <= h['start_tick'] or h['max_clear_ticks'] < 50 or h['support_loss_ticks']
                   or not h['landed'] for h in halves)
            or any(a['end_tick'] != b['start_tick'] or a['side'] == b['side'] for a,b in zip(halves, halves[1:]))
            or halves[-1]['end_tick'] > handoff['tick'] or handoff['quiet_ticks'] < 50 or turn['settle_flight_ticks'] >= 50
            or turn['max_center_drift_m'] > MAX_CENTER_DRIFT_M or handoff['pelvis_displacement_m'] > MAX_CENTER_DRIFT_M
            or not 0 < turn['turn_work_j'] <= 100*len(halves)):
        reasons.append('in-place pivot support, drift, work or settle criterion failed')
    if row['phases'][0]['start_tick'] != handoff['tick']:
        reasons.append('forward walking did not follow the measured handoff')
    for phase in row['phases']:
        for flight in phase['flights']:
            if flight['clear_ticks'] < 50:
                continue
            travel = np.subtract(flight['landing_xy_m'], flight['takeoff_xy_m'])
            lead = np.subtract(flight['landing_xy_m'], flight['support_xy_m'])
            forward, sideways = local_xy(travel, yaws[i])
            if (flight['takeoff_tick'] <= handoff['tick'] or forward < .04 or abs(sideways) > .025
                    or abs(local_xy(lead, yaws[i])[0] - stride) > STRIDE_TOLERANCE):
                reasons.append('footfall missed the post-turn forward axis or order')
    return reasons
