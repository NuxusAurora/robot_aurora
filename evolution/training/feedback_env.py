"""Isolated v2 observation adapter for guarded neural PPO training."""
import gymnasium as gym
import numpy as np
from core.locomotion.feedback_policy import FeedbackObservation, OBS_SIZE
from evolution.training.motion_env import MotionTrainingEnv

class FeedbackTrainingEnv(MotionTrainingEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)

    def observe(self):
        return np.asarray(FeedbackObservation.encode(self.physics, self.previous,
                          self.physics.data.time).values, dtype=np.float32)
