"""An isolated standard-floor jump trial using the guarded motion interface."""
import hashlib
import io
import time

import mujoco
import numpy as np

from core.guardian.safety import SafetyTrip
from core.locomotion.protocol import MotionCorrection
from scripts.run_simulation import observed_actor, viewer_context
from simulation.motion_env import MotionEnv
from simulation.sensors import CONTACT_THRESHOLD_N


class JumpActor:
    """Radial basis network with state feedback and symmetric sagittal outputs."""
    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != (3, 6) or not np.isfinite(self.weights).all():
            raise ValueError('invalid jump network')

    @classmethod
    def load(cls, path, expected_sha):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError('jump candidate changed')
        return cls.from_bytes(raw)

    @classmethod
    def from_bytes(cls, raw):
        return cls.from_weights(np.load(io.BytesIO(raw), allow_pickle=False))

    @classmethod
    def from_weights(cls, weights):
        if not isinstance(weights, np.ndarray):
            raise ValueError('expected a jump weight array')
        if weights.shape == PhaseJumpActor.SHAPE:
            return PhaseJumpActor(weights)
        return cls(weights)

    def predict(self, phase, state):
        basis = np.exp(-((phase - np.array([.25, .52, .68, .85])) / .13) ** 2)
        features = np.r_[basis, state.linear_velocity[2], state.orientation[2]]
        hip, knee, ankle = np.tanh(self.weights @ features)
        return MotionCorrection.from_array(np.array([hip, 0, 0, knee, ankle, 0] * 2))


class PhaseJumpActor:
    """A phase RBF network with a learned linear projection of live body feedback."""
    SCHEMA = 'g1-jump-phase-feedback-v2'
    CENTERS = np.arange(100) / 100.
    SHAPE = (3, len(CENTERS) + 4)

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != self.SHAPE or not np.isfinite(self.weights).all():
            raise ValueError('invalid phase jump network')

    @classmethod
    def features(cls, phase, state):
        if not 0. <= phase <= 1.:
            raise ValueError('jump phase outside [0, 1]')
        activity = np.exp(-.5 * ((phase - cls.CENTERS) / .0065) ** 2)
        return np.r_[activity / activity.sum(), state.linear_velocity[0], state.linear_velocity[2],
                     state.orientation[2], state.angular_velocity[1]]

    def predict(self, phase, state):
        hip, knee, ankle = np.clip(self.weights @ self.features(phase, state), -1., 1.)
        return MotionCorrection.from_array(np.array([hip, 0, 0, knee, ankle, 0] * 2))


def has_body_ground_support(env, wrench):
    for index, contact in enumerate(env.data.contact):
        a, b = contact.geom
        if contact.efc_address < 0 or env.robot.floor not in (a, b):
            continue
        other = b if a == env.robot.floor else a
        if other not in env.robot.foot_geoms:
            mujoco.mj_contactForce(env.model, env.data, index, wrench)
            if wrench[0] > CONTACT_THRESHOLD_N:
                return True
    return False


def trial(actor, seed, viewer=False, requests=None):
    rng = np.random.default_rng(seed)
    env = MotionEnv(f'jump-{seed}', pitch_rad=rng.uniform(-.001, .001))
    feet = list(env.robot.foot_geoms)
    wrench = np.empty(6)
    flight = quiet = flights = max_flight = 0
    peak = flight_peak = drift = upward = 0.
    standing_height = env.last_verified_sample.state.base_height
    landed = corrective_step = False
    trip_reason = None
    initial_quiet = 0
    joint_speed = 0.
    fastest_joint = None
    stop_linear = stop_angular = None
    first_body_contact_step = None
    tripped = interrupted = False
    with viewer_context(env, viewer) as window:
        policy = observed_actor(actor, window, 'jump_in_place')
        try:
            if window is not None:
                window.sync()
                started = time.monotonic()
            for tick in range(2250):
                if (requests and requests(tick)) or (window and not window.is_running()):
                    env.submit(dict(action='emergency_stop', sequence_id=3))
                    interrupted = True
                    break
                if tick == 250:
                    origin = env.data.xpos[env.robot.pelvis, :2].copy()
                    foot_origin = env.data.geom_xpos[feet, :2].copy()
                    env.submit_motion(dict(action='jump_in_place', sequence_id=1, timeout_steps=1001))
                if tick == 1250:
                    env.submit(dict(action='stop', sequence_id=2))
                if 250 <= tick < 1250:
                    if tick % 10 == 0:
                        correction = policy.predict((tick-250)/1000, env.last_verified_sample.state)
                    env.step(correction=correction)
                else:
                    env.step()
                state = env.last_verified_sample.state
                if first_body_contact_step is None and has_body_ground_support(env, wrench):
                    first_body_contact_step = env.steps
                speed = max(map(abs, state.joint_velocity))
                if speed > joint_speed:
                    joint_speed = speed
                    joint_index = next(i for i, v in enumerate(state.joint_velocity) if abs(v) == speed)
                    fastest_joint = env.robot.limits[joint_index].name
                supported = state.foot_contact.left and state.foot_contact.right
                linear = np.linalg.norm(state.linear_velocity)
                angular = np.linalg.norm(state.angular_velocity)
                stable = (supported and state.base_height >= standing_height - .04
                          and linear < .05 and angular < .15
                          and abs(state.orientation[0]) > .995)
                if tick < 250:
                    initial_quiet = initial_quiet + 1 if stable else 0
                else:
                    drift = max(drift, float(np.linalg.norm(env.data.xpos[env.robot.pelvis, :2] - origin)))
                    foot_drift = np.linalg.norm(env.data.geom_xpos[feet, :2] - foot_origin, axis=1).max()
                    drift = max(drift, float(foot_drift))
                    clearance = float(np.min(env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0]))
                    airborne = first_body_contact_step is None and not (state.foot_contact.left or state.foot_contact.right)
                    if airborne and clearance > .001:
                        flight += 1
                        flights += int(flight == 10)
                        max_flight = max(flight, max_flight)
                        flight_peak = max(flight_peak, clearance)
                        if flight >= 10:
                            peak = max(peak, flight_peak)
                    else:
                        flight = 0
                        flight_peak = 0.
                    if landed and not supported:
                        corrective_step = True
                    landed |= bool(flights and supported)
                    upward = max(upward, state.linear_velocity[2])
                    if tick >= 1250:
                        quiet = quiet + 1 if stable else 0
                        stop_linear = max(stop_linear or 0., float(linear))
                        stop_angular = max(stop_angular or 0., float(angular))
                if window is not None and env.steps % 10 == 0:
                    time.sleep(max(0., started + env.data.time - time.monotonic()))
                    window.sync()
        except SafetyTrip as error:
            tripped = True
            trip_reason = str(error)
    return dict(seed=seed, steps=env.steps, initial_quiet_ticks=initial_quiet, flights=flights,
                flight_ticks=max_flight, clearance_m=peak, drift_m=drift, quiet_ticks=quiet,
                first_body_contact_step=first_body_contact_step,
                upward_m_s=upward, corrective_step=corrective_step, safety_trip=tripped,
                trip_reason=trip_reason, interrupted=interrupted, peak_verified_joint_speed_rad_s=joint_speed,
                fastest_joint=fastest_joint, stop_max_linear_m_s=stop_linear, stop_max_angular_rad_s=stop_angular)
