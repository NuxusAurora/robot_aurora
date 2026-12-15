import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core.evaluator.walking import verdict
from core.locomotion.footsteps import FootActor, FootFrame, SIDES, StepSequence
from evolution.training.footsteps import examples, train_pair
from simulation.motion_env import MotionEnv
from simulation.walking import surface_spec, walk

ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT/'evolution/candidates/nb11-development-d'
ARCHIVE = ROOT/'artifacts/reports/nb11/standard-acceptance'


def actors():
    return {s: FootActor.load(PAIR/f'{s}.pt', s, .08) for s in SIDES}


class FootstepTests(unittest.TestCase):
    def test_contact_driven_sequence_counts_individual_feet_and_odd_tail(self):
        seq = StepSequence(3, 'left')
        for evidence in [(0, True, .08, False), (2, True, .08, False), (1, False, .08, False),
                         (1, True, .08, True), (1, True, float('nan'), False), (1, True, .01, False)]:
            self.assertFalse(seq.confirm(*evidence))
            self.assertEqual((seq.side, seq.completed), ('left', 0))
        for side in ('left', 'right', 'left'):
            self.assertEqual(side, seq.side)
            self.assertTrue(seq.confirm(1, True, .08))
        self.assertFalse(seq.confirm(1, True, .08))

    def test_neural_responses_to_terrain_and_live_state_and_weight_compatibility(self):
        env = MotionEnv('observations', surface_spec('uneven', 991))
        env.data.qpos[0] += .30
        import mujoco
        mujoco.mj_forward(env.model, env.data)
        frame = FootFrame.measure(env, 'right', .08)
        # Crossing a tile edge changes the predicted landing height in the input.
        self.assertNotEqual(frame.surface_rise_m, 0.)
        obs = np.array(frame.observe(env, 500))
        actor = actors()['right']
        flat = obs.copy()
        flat[2] = 0.
        self.assertGreater(np.max(abs(actor.predict(obs).offsets()-actor.predict(flat).offsets())), 1e-5)
        tilted = obs.copy()
        tilted[5] += .03
        self.assertGreater(np.max(abs(actor.predict(obs).offsets()-actor.predict(tilted).offsets())), .002)
        with self.assertRaises(ValueError):
            FootActor.load(PAIR/'right.pt', 'left', .08)
        with self.assertRaises(ValueError):
            actor.predict(np.full(10, np.nan))

    def test_training_is_per_primitive_and_fits_perturbed_feedback(self):
        g,h,x,y,dx,dy = examples((.5,1.),'left',.08,.12,0.,.85,0.,(1.,1.))
        self.assertEqual((g,h,x.shape,y.shape), (.5,1.,(600,7),(600,12)))
        self.assertTrue(np.any(dx) and np.any(dy))
        actor = actors()['left']
        features = np.column_stack((np.arange(600)/600, np.full(600,.04), np.full(600,.003), x))
        with torch.no_grad():
            mse = np.mean((actor(torch.tensor(features,dtype=torch.float32)).numpy()-y)**2)
        self.assertLess(mse,.0001)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            train_pair(Path(tmp)/'bad', .4)

    def test_two_steps_use_one_physics_reset_and_two_spinal_commands(self):
        commands, resets = [], []
        class Observed(MotionEnv):
            def reset(self, *args, **kwargs):
                resets.append(self.episode_id)
                return super().reset(*args, **kwargs)
            def submit_motion(self, command):
                commands.append((command.action, self.steps))
                return super().submit_motion(command)
        with patch('simulation.walking.MotionEnv', Observed):
            row = walk(actors(), 2, 'left', .08)
        self.assertEqual(resets, ['composed-footsteps'])
        self.assertEqual(commands, [('step_left',500),('step_right',6500)])
        self.assertFalse(verdict(row,2,'left',.08))
        self.assertEqual(row['hold_ticks'], 1000)

    def test_emergency_and_viewer_closure_do_not_start_next_primitive(self):
        row = walk(actors(),3,'right',.08,requests=lambda t: 'emergency_stop' if t == 507 else None)
        self.assertTrue(row['interrupted'])
        self.assertEqual(row['completed_ticks'],507)
        self.assertFalse(row['control']['actuation_enabled'])
        with patch('scripts.run_simulation.native_viewer') as viewer:
            viewer.return_value.__enter__.return_value.is_running.return_value = False
            row = walk(actors(),2,'right',.08,viewer=True)
        self.assertTrue(row['interrupted'])
        self.assertFalse(row['control']['actuation_enabled'])
        json.dumps(row, allow_nan=False)

    def test_ordinary_walking_stop_finishes_current_landing_and_holds(self):
        row = walk(actors(),3,'right',.08,requests=lambda t: 'stop' if t >= 1500 else None)
        self.assertEqual((row['interrupted'],len(row['phases']),row['hold_ticks']),(True,1,1000))
        self.assertEqual(row['control']['action'],'stop')
        self.assertTrue(verdict(row,3,'right',.08))
