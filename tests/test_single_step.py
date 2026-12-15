import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from core.evaluator.single_step import SingleStepMeasurements, cases, qualified
from core.guardian.safety import SafetyTrip
from core.locomotion.single_step import CLOCK_SIZE, DECISIONS, STATE_SIZE, SingleStepActor, observation
from core.memory.registry import sha256
from evolution.experiments.single_step_teacher import SingleStepReference, reference_frames, teacher_labels
from scripts.evaluate_single_step import ZeroOutput, frozen_actor, trial
from scripts.train_single_step import TRAIN_SEEDS, VALID_SEEDS, fit
from simulation.motion_env import MotionEnv
from simulation.single_step import INITIAL_STAND_TICKS, run_single_step
from simulation.terrains.catalog import TerrainSpec


class SingleStepPolicyTests(unittest.TestCase):
    def test_observation_uses_measured_pose_and_bounded_phase(self):
        env = MotionEnv('nb10-policy')
        env.reset(roll_rad=.002, pitch_rad=-.001)
        obs = observation(env, 0)
        self.assertEqual(len(obs), CLOCK_SIZE + STATE_SIZE)
        self.assertAlmostEqual(obs[CLOCK_SIZE + 2], .002)
        self.assertAlmostEqual(obs[CLOCK_SIZE + 3], -.001)
        self.assertEqual(observation(env, 120)[0], .2)
        with self.assertRaises(ValueError):
            observation(env, DECISIONS)

    def test_weights_roundtrip_reject_overwrite_invalid_schema_and_nonfinite(self):
        actor = SingleStepActor()
        obs = np.zeros(CLOCK_SIZE + STATE_SIZE)
        with TemporaryDirectory() as root:
            path = Path(root)/'actor.pt'
            actor.save(path)
            self.assertEqual(frozen_actor(path, sha256(path)).predict(obs), actor.predict(obs))
            with self.assertRaises(FileExistsError):
                actor.save(path)
            with self.assertRaises(ValueError):
                frozen_actor(path, '0' * 64)
            raw = torch.load(path, weights_only=True)
            raw['schema'] = 'g1-step-stop-v1'
            buffer = io.BytesIO()
            torch.save(raw, buffer)
            buffer.seek(0)
            with self.assertRaises(ValueError):
                SingleStepActor.load(buffer)
        obs[-1] = np.nan
        with self.assertRaises(ValueError):
            actor.predict(obs)

    def test_first_generation_single_step_weights_still_load(self):
        actor = SingleStepActor(refine_phase=False)
        obs = np.linspace(-.01, .01, CLOCK_SIZE + STATE_SIZE)
        with TemporaryDirectory() as root:
            path = Path(root)/'older.pt'
            actor.save(path)
            loaded = SingleStepActor.load(path)
            self.assertFalse(loaded.refine_phase)
            self.assertEqual(loaded.predict(obs), actor.predict(obs))


class SingleStepTeacherTests(unittest.TestCase):
    def test_reference_moves_only_swing_foot_and_centers_pelvis(self):
        ref = SingleStepReference()
        _, start = ref.targets(0.)
        _, airborne = ref.targets(6.2)
        pelvis, finish = ref.targets(12.)
        np.testing.assert_allclose(airborne[0], start[0])
        np.testing.assert_allclose(finish[0], start[0])
        self.assertGreater(airborne[1][2] - start[1][2], .020)
        np.testing.assert_allclose(finish[1] - start[1], [.08, 0., 0.])
        np.testing.assert_allclose(pelvis[:2] - ref.initial[:2], [.04, 0.])

    def test_reference_is_finite_and_fit_learns_sensor_response_from_training_only(self):
        ref = reference_frames()
        self.assertEqual(ref[0].shape, (DECISIONS, 12))
        self.assertLessEqual(np.abs(ref[0]).max(), 1)
        x = np.zeros((DECISIONS, CLOCK_SIZE + STATE_SIZE), dtype=np.float32)
        x[:, 0] = np.arange(DECISIONS) / DECISIONS
        x[:, CLOCK_SIZE:CLOCK_SIZE + 2] = ref[1]
        y = teacher_labels(x, np.arange(DECISIONS), ref)
        actor, curve, pairs = fit(x, y, x.copy(), y.copy(), ref, 9, 2)
        self.assertGreater(pairs, DECISIONS // 2)
        self.assertEqual(curve[-1]['update'], 2)
        shifted = x[0].copy()
        shifted[CLOCK_SIZE] += .002
        label_delta = teacher_labels(shifted[None, :], [0], ref)[0] - y[0]
        with torch.no_grad():
            prediction = actor(torch.tensor(shifted)) - actor(torch.tensor(x[0]))
        np.testing.assert_allclose(prediction.numpy(), label_delta, atol=.0005)


class SingleStepExecutionTests(unittest.TestCase):
    def test_inference_fault_latches_and_freezes_guardian(self):
        env = MotionEnv('nb10-fault')
        bad = Mock()
        bad.predict.side_effect = ValueError('invalid neural output')
        with self.assertRaisesRegex(ValueError, 'invalid neural output'):
            run_single_step(env, bad)
        self.assertEqual(env.steps, INITIAL_STAND_TICKS)
        self.assertFalse(env.control_status()['actuation_enabled'])
        with self.assertRaises(SafetyTrip):
            env.step()

    def test_last_unsettled_tick_blocks_start_and_surface_is_checked(self):
        env = MotionEnv('nb10-unsettled')
        actor = Mock()
        with patch('simulation.single_step.ready_to_hold', side_effect=[True] * (INITIAL_STAND_TICKS - 1) + [False]):
            with self.assertRaisesRegex(SafetyTrip, 'initial stance'):
                run_single_step(env, actor)
        actor.predict.assert_not_called()
        other = MotionEnv('nb10-wrong-surface', TerrainSpec(friction=.4))
        with self.assertRaises(ValueError):
            run_single_step(other, actor)
        self.assertEqual(other.steps, 0)

    def test_emergency_during_motion_freezes_before_next_physics_tick(self):
        env = MotionEnv('nb10-emergency')
        def interrupt(env):
            if env.steps == INITIAL_STAND_TICKS + 3:
                env.submit(dict(action='emergency_stop', sequence_id=3))
        with self.assertRaises(SafetyTrip):
            run_single_step(env, ZeroOutput(), on_tick=interrupt)
        self.assertEqual(env.steps, INITIAL_STAND_TICKS + 3)
        self.assertFalse(env.control_status()['actuation_enabled'])

    def test_fixed_stop_requires_fifty_consecutive_quiet_samples(self):
        env = MotionEnv('nb10-refuse-capture')
        # Exercise the real guard and command transition with a short test policy clock.
        with (patch('simulation.single_step.DECISIONS', 6),
              patch('simulation.single_step.ready_to_hold',
                    side_effect=[True] * (INITIAL_STAND_TICKS + 10) + [False] + [True] * 49)):
            with self.assertRaisesRegex(SafetyTrip, 'before fixed stop'):
                run_single_step(env, ZeroOutput())
        self.assertEqual(env.steps, INITIAL_STAND_TICKS + 60)
        self.assertEqual(env.spinal.action, 'emergency_stop')


class SingleStepEvaluatorTests(unittest.TestCase):
    def test_contact_clearance_and_airborne_forward_travel_are_measured_separately(self):
        env = MotionEnv('nb10-contact')
        m = SingleStepMeasurements(env)
        # Ground sliding before takeoff cannot be credited as airborne travel.
        m.track_contact(1, True, 0., .059)
        for tick in range(2, 72):
            height = .004 if tick == 30 else .006
            m.track_contact(tick, False, height, .061)
        m.track_contact(72, True, 0., .062)
        first, = m.flights
        self.assertAlmostEqual(first['airborne_forward_m'], .002)
        self.assertEqual(first['max_contiguous_clear_ticks'], 41)
        self.assertEqual(first['touchdown_step'], 72)
        m.track_contact(73, False, .00001, .062)
        m.track_contact(74, True, 0., .062)
        self.assertEqual(len(m.flights), 2)

    def test_disjoint_complete_suite_and_rejected_static_control(self):
        suite = cases()
        self.assertFalse(set(TRAIN_SEEDS + VALID_SEEDS) & {s for _, s, _ in suite})
        rows = [dict(split=g, seed=s, angle_bound_rad=a, passed=True) for g, s, a in suite]
        self.assertTrue(qualified(rows))
        self.assertFalse(qualified(rows[1:] + rows[1:2]))
        rows[-1]['passed'] = False
        self.assertFalse(qualified(rows))
        row = trial(('test', 8761, .003), ZeroOutput())
        self.assertEqual(row['final_control']['action'], 'stop')
        self.assertEqual(row['double_support_hold_ticks'], 1000)
        self.assertFalse(row['passed'])
        self.assertEqual(row['flights'], [])
        self.assertIn('final foot or pelvis displacement outside limits', row['reasons'])
