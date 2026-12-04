import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from core.cerebellum.protocol import POLICY_PERIOD, StandObservation
from evolution.training.standing_env import PUSH_LENGTH, PUSH_START, TEST_PUSH_N, StandingEnv


class StandingEnvTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        check_env(StandingEnv(horizon=40, scenario="static"), skip_render_check=True)

    def test_contact_curricula_only_change_training_rollouts(self):
        for curriculum, short in (("landing", 14), ("contact", 7)):
            with self.subTest(curriculum=curriculum):
                with self.assertRaises(ValueError):
                    StandingEnv(scenario="static", curriculum=curriculum)
                env = StandingEnv(horizon=100, curriculum=curriculum)
                horizons = set()
                for seed in range(64):
                    env.reset(seed=seed)
                    horizons.add(env.episode_horizon)
                    self.assertEqual(env.physics.guardian.deadline_step, POLICY_PERIOD * env.episode_horizon)
                    if len(horizons) == 2:
                        break
                self.assertEqual(horizons, {short, 100})

    def test_seeded_initial_state_noise_and_physics_are_reproducible(self):
        env = StandingEnv(horizon=2, scenario="static")
        runs = []
        for _ in range(2):
            obs, initial = env.reset(seed=89)
            raw = StandObservation.from_sample(env.physics.last_verified_sample)
            self.assertFalse(np.array_equal(obs[:81], np.array(raw.values[:81], dtype=np.float32)))
            self.assertEqual(initial["force_xy_n"], (0., 0.))
            self.assertTrue(env.observation_space.contains(obs))
            obs, reward, term, trunc, _ = env.step(np.zeros(4, dtype=np.float32))
            self.assertFalse(term or trunc)
            self.assertEqual(env.physics.steps, POLICY_PERIOD)
            runs.append((obs.tolist(), reward, initial))
            _, _, term, trunc, info = env.step(np.zeros(4))
            self.assertFalse(term)
            self.assertTrue(trunc)
            self.assertEqual(info["verified_ticks"], 2*POLICY_PERIOD)
            with self.assertRaisesRegex(RuntimeError, "reset"):
                env.step(np.zeros(4))
        self.assertEqual(*runs)
        _, different = env.reset(seed=90)
        self.assertNotEqual(different["roll_rad"], initial["roll_rad"])

    def test_timed_external_pelvis_push_releases(self):
        env = StandingEnv(horizon=50, scenario="forward")
        _, initial = env.reset(seed=123)
        self.assertEqual(initial["force_xy_n"], (TEST_PUSH_N, 0.))
        for decision in range(PUSH_START + PUSH_LENGTH + 1):
            _, _, terminated, _, _ = env.step(np.zeros(4))
            self.assertFalse(terminated)
            expected = TEST_PUSH_N if PUSH_START <= decision < PUSH_START + PUSH_LENGTH else 0.
            self.assertEqual(env.physics.data.xfrc_applied[env.physics.robot.pelvis, 0], expected)

    def test_safety_trip_terminates_and_is_counted_separately_from_horizon(self):
        env = StandingEnv(horizon=10)
        env.reset(seed=2)
        env.physics.data.ctrl[0] += .01
        obs, reward, term, trunc, info = env.step(np.zeros(4))
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(reward, -10.)
        self.assertTrue(info["failure"].startswith("guardian:"))
        self.assertEqual(info["verified_ticks"], 0)
        self.assertTrue(np.isfinite(obs).all())
