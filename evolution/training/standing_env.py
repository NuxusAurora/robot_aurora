"""Gymnasium standing task using the same checked physics ticks as the local runtime."""

import math

import gymnasium as gym
import numpy as np

from core.cerebellum.protocol import OBS_SIZE, OFFSET_LIMIT_RAD, POLICY_PERIOD, ZERO, StandCorrection, StandObservation
from core.guardian.safety import SafetyTrip
from simulation.mujoco_env import MujocoEnv

PUSH_START = 30  # policy decisions from reset
PUSH_LENGTH = 7
TEST_PUSH_N = 55.
NOISE_SD = .005
DIRECTIONS = {"forward": 0., "backward": math.pi, "left": math.pi/2, "right": -math.pi/2}
CURRICULA = ("standard", "landing", "contact")


def tilt_rad(orientation) -> float:
    return 2 * math.asin(min(1., math.hypot(orientation[1], orientation[2])))


class StandingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, horizon: int = 100, scenario: str = "train", curriculum: str = "standard"):
        if not 1 <= horizon <= 1500 or scenario not in ("train", "static", "random", *DIRECTIONS):
            raise ValueError("invalid standing horizon or perturbation scenario")
        self.horizon, self.scenario = horizon, scenario
        if curriculum not in CURRICULA or (curriculum != "standard" and scenario != "train"):
            raise ValueError("curriculum is only available for training rollouts")
        self.curriculum = curriculum
        self.action_space = gym.spaces.Box(-1., 1., (4,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.physics = MujocoEnv("standing")
        self.dt = self.physics.model.opt.timestep
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        roll, pitch = map(float, rng.uniform(-.035, .035, 2))
        lift = float(rng.uniform(0., .008))
        self.episode_horizon = self.horizon
        if self.curriculum == "landing" and rng.random() < .6:
            # Additional short training episodes expose the initial contact transient more often.
            roll, pitch = map(float, rng.uniform(-.04, .04, 2))
            lift = float(rng.uniform(.004, .009))
            self.episode_horizon = min(self.horizon, 14)
        elif self.curriculum == "contact" and rng.random() < .9:
            roll = float(rng.uniform(-.026, .026))
            pitch = float(rng.choice([-1., 1.]) * rng.uniform(.012, .042))
            lift = float(rng.uniform(.004, .009))
            self.episode_horizon = min(self.horizon, 7)
        angle = DIRECTIONS.get(self.scenario)
        if angle is None:
            angle = float(rng.uniform(-math.pi, math.pi))
        magnitude = TEST_PUSH_N
        if self.scenario == "static":
            magnitude = 0.
        elif self.scenario == "train":
            magnitude = 0. if rng.random() < .35 else float(rng.uniform(20., 65.))
        self.force = (magnitude * math.cos(angle), magnitude * math.sin(angle))
        self.initial = {"roll_rad": roll, "pitch_rad": pitch, "lift_m": lift, "force_xy_n": self.force}
        self.physics.reset(lift, roll_rad=roll, pitch_rad=pitch)
        self.physics.submit({"action": "stand", "sequence_id": 1,
                             "parameters": {"timeout_steps": self.episode_horizon * POLICY_PERIOD}})
        self.previous = ZERO
        self.decisions = self.verified_ticks = self.stable_ticks = 0
        self.squared_tilt = self.peak_push_tilt = self.peak_offset = 0.
        initial = self.physics.last_verified_sample.state
        self.peak_tilt = tilt_rad(initial.orientation)
        self.min_height = initial.base_height
        self.recovery_s = self.failure = None
        self.done = False
        return self._observation(), self.initial.copy()

    def _observation(self):
        obs = StandObservation.from_sample(self.physics.last_verified_sample, self.previous)
        values = np.array(obs.values, dtype=np.float32)
        # Noise affects continuous proprioception/IMUs, never Guardian's measurements.
        values[:81] += self.np_random.normal(0., NOISE_SD, 81).astype(np.float32)
        return values

    def _measure_tick(self):
        p = self.physics
        state = p.last_verified_sample.state
        tilt = tilt_rad(state.orientation)
        speed = math.hypot(*state.angular_velocity[:2])
        self.verified_ticks += 1
        self.squared_tilt += tilt * tilt
        self.peak_tilt = max(self.peak_tilt, tilt)
        self.min_height = min(self.min_height, state.base_height)
        if any(self.force) and p.steps > PUSH_START * POLICY_PERIOD:
            self.peak_push_tilt = max(self.peak_push_tilt, tilt)
            release = (PUSH_START + PUSH_LENGTH) * POLICY_PERIOD
            if p.steps > release and self.recovery_s is None:
                self.stable_ticks = self.stable_ticks + 1 if tilt <= math.radians(1) and speed <= .08 else 0
                if self.stable_ticks == 100:  # first continuous 0.2 s stable window
                    self.recovery_s = (p.steps - self.stable_ticks - release) * self.dt
        if tilt > math.radians(15) or state.base_height < .70:
            self.failure = "fall"
            p.submit({"action": "emergency_stop", "sequence_id": 2})
        return tilt, speed

    def step(self, action):
        if self.done:
            raise RuntimeError("reset the standing environment before stepping")
        correction = StandCorrection.from_unit(action)
        p = self.physics
        push = PUSH_START <= self.decisions < PUSH_START + PUSH_LENGTH
        p.data.xfrc_applied[p.robot.pelvis, :2] = self.force if push else (0., 0.)
        previous = self.previous
        self.previous = correction
        self.peak_offset = max(self.peak_offset, max(map(abs, correction.joint_offset)))
        self.decisions += 1
        tilt = speed = 0.
        peak_joint_speed = 0.
        try:
            for _ in range(POLICY_PERIOD):
                p.step(correction=correction)
                tilt, speed = self._measure_tick()
                if self.curriculum != "standard":
                    peak_joint_speed = max(peak_joint_speed, *map(abs, p.last_verified_sample.state.joint_velocity))
                if self.failure:
                    break
        except SafetyTrip as error:
            self.failure = f"guardian: {error}"
        terminated = self.failure is not None
        truncated = not terminated and self.decisions == self.episode_horizon
        self.done = terminated or truncated
        reward = (math.exp(-((tilt/.04)**2)) + .25 * math.exp(-((speed/.35)**2))
                  - .02 * float(np.mean(np.square(action))))
        if terminated:
            reward = -10.
        if self.curriculum == "landing":
            reward -= 4.*max(0., peak_joint_speed - .6)**2
            if terminated:
                reward = -40.
        elif self.curriculum == "contact" and self.decisions <= 7:
            change = (np.asarray(correction.joint_offset) - previous.joint_offset) / OFFSET_LIMIT_RAD
            asymmetry = np.asarray(action[:2]) - action[2:]
            reward = (1. - 2.*peak_joint_speed**2 - .2*float(np.mean(change**2))
                      - .15*float(np.mean(asymmetry**2)) - 10.*tilt**2)
            if terminated:
                reward = -60.
        return self._observation(), reward, terminated, truncated, self.metrics() if self.done else {}

    def metrics(self) -> dict:
        return {"physics_steps": self.physics.steps, "decisions": self.decisions,
                "verified_ticks": self.verified_ticks, "failure": self.failure,
                "min_height_m": self.min_height, "peak_tilt_rad": self.peak_tilt,
                "rms_tilt_rad": math.sqrt(self.squared_tilt / max(1, self.verified_ticks)),
                "peak_push_tilt_rad": self.peak_push_tilt, "recovery_s": self.recovery_s,
                "max_abs_offset_rad": self.peak_offset}
