"""Physical qualification of one right forward step on standard flat ground."""
import math

import numpy as np

from core.evaluator.step_stop_metrics import HOLD_TICKS, Measurements, TICK_S
from simulation.single_step import INITIAL_STAND_TICKS, MOTION_TICKS


POLICY = 'g1-standard-flat-single-forward-step-v1'
FIXED_SEEDS = range(8200000, 8200020)
CONFIRMATION_SEEDS = range(8300000, 8300016)


class SingleStepMeasurements:
    def __init__(self, env):
        self.quiet = Measurements()
        self.soles = [[g for g, s in env.robot.foot_geoms.items() if s == side] for side in ('left', 'right')]
        self.radii = env.model.geom_size[self.soles[1], 0]
        self.initial_feet = self.initial_pelvis = None
        self.start_step = self.stop_step = None
        self.left_ungrounded_ticks = self.clear_ticks = 0
        self.left_excursion = self.work = 0.
        self.right_dx = self.prev_right_dx = self.pelvis_dx = self.pelvis_dy = 0.
        self.flights = []
        self.current_flight = None
        self.quiet.observe(env)

    def feet_xy(self, env):
        return env.data.geom_xpos[self.soles, :2].mean(axis=1)

    def start(self, env):
        self.start_step = env.steps
        self.initial_feet = self.feet_xy(env)
        self.initial_pelvis = env.data.qpos[:2].copy()

    def capture(self, env):
        self.stop_step = env.steps
        self.quiet.capture_xy = env.data.qpos[:2].copy()

    def observe(self, env):
        self.quiet.observe(env)
        state = env.last_verified_sample.state
        self.work += float(np.abs(env.data.actuator_force * state.joint_velocity).sum() * TICK_S)
        if self.start_step is None:
            return
        feet = self.feet_xy(env) - self.initial_feet
        pelvis = env.data.qpos[:2] - self.initial_pelvis
        self.pelvis_dx, self.pelvis_dy = map(float, pelvis)
        self.right_dx = float(feet[1, 0])
        self.left_excursion = max(self.left_excursion, math.hypot(*feet[0]))
        self.left_ungrounded_ticks += int(not state.foot_contact.left)
        clearance = float(np.min(env.data.geom_xpos[self.soles[1], 2] - self.radii))
        self.track_contact(env.steps, state.foot_contact.right, clearance, self.right_dx)

    def track_contact(self, tick, grounded, clearance, dx):
        if not grounded:
            if self.current_flight is None:
                self.current_flight = dict(first_airborne_step=tick, takeoff_dx_m=self.prev_right_dx,
                                           max_contiguous_clear_ticks=0, peak_sole_clearance_m=0.)
            f = self.current_flight
            self.clear_ticks = self.clear_ticks + 1 if clearance >= .005 else 0
            f['max_contiguous_clear_ticks'] = max(f['max_contiguous_clear_ticks'], self.clear_ticks)
            f['peak_sole_clearance_m'] = max(f['peak_sole_clearance_m'], clearance)
        elif self.current_flight is not None:
            self.current_flight.update(touchdown_step=tick, touchdown_dx_m=dx,
                                       airborne_forward_m=self.prev_right_dx - self.current_flight['takeoff_dx_m'])
            self.flights.append(self.current_flight)
            self.current_flight = None
            self.clear_ticks = 0
        self.prev_right_dx = dx

    def result(self, env, failure=None):
        m, status = self.quiet, env.control_status()
        reasons = [] if failure is None else [failure]
        if (self.start_step != INITIAL_STAND_TICKS or self.stop_step != INITIAL_STAND_TICKS + MOTION_TICKS
                or env.steps != INITIAL_STAND_TICKS + MOTION_TICKS + HOLD_TICKS):
            reasons.append('incomplete step or hold')
        if status['action'] != 'stop' or not status['actuation_enabled'] or status['stop_reason'] is not None:
            reasons.append('did not finish in an actuated fixed stop')
        if len(self.flights) != 1 or self.current_flight is not None:
            reasons.append('expected exactly one right-foot flight and touchdown')
        elif (self.flights[0]['max_contiguous_clear_ticks'] < 50 or self.flights[0]['airborne_forward_m'] < .05
              or not .06 <= self.flights[0]['touchdown_dx_m'] <= .12):
            reasons.append('insufficient swing clearance, forward travel or touchdown placement')
        if self.left_ungrounded_ticks or self.left_excursion > .015:
            reasons.append('support foot lifted or slipped')
        if not .06 <= self.right_dx <= .12 or not .02 <= self.pelvis_dx <= .09 or abs(self.pelvis_dy) > .03:
            reasons.append('final foot or pelvis displacement outside limits')
        if self.work > 100:
            reasons.append('mechanical work exceeds 100 J')
        reasons.extend(m.hold_failures())
        return dict(passed=not reasons, reasons=reasons, steps=env.steps, motion_start_step=self.start_step,
                    stop_capture_step=self.stop_step, flights=self.flights, unfinished_flight=self.current_flight,
                    left_ungrounded_ticks=self.left_ungrounded_ticks, max_left_excursion_m=self.left_excursion,
                    right_final_dx_m=self.right_dx, pelvis_final_dx_m=self.pelvis_dx, pelvis_final_dy_m=self.pelvis_dy,
                    work_j=self.work, min_base_height_m=m.min_height, max_tilt_rad=m.max_tilt,
                    max_joint_speed_rad_s=m.max_joint_speed, hold_ticks=m.hold_ticks,
                    double_support_hold_ticks=m.contact_ticks, final_window_ticks=m.final_ticks,
                    max_hold_drift_m=m.drift, max_final_linear_m_s=m.final_linear,
                    max_final_angular_rad_s=m.final_angular, max_final_joint_rad_s=m.final_joint,
                    max_final_tilt_rad=m.final_tilt, final_control=status)


def cases():
    return ([('fixed', s, .003) for s in FIXED_SEEDS] +
            [('confirmation', s, .005) for s in CONFIRMATION_SEEDS])


def qualified(rows):
    return (sorted((r['split'], r['seed'], r['angle_bound_rad']) for r in rows) == sorted(cases())
            and all(r['passed'] is True for r in rows))
