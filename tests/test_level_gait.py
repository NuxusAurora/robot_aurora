from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core.locomotion.level_gait import LevelGaitActor, sequence
from core.memory.registry import sha256
from evolution.training.level_gait import read_samples, train
from scripts.evaluate_level_gait import main as evaluate_gait, snapshot
from simulation.level_gait import run_level_gait


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT/'artifacts/reports/nb12/demonstrations/samples'


class LevelGaitPolicyTests(unittest.TestCase):
    def test_constant_phase_target_is_flat_at_both_boundaries_and_legacy_loads(self):
        actor = LevelGaitActor()
        progress = torch.linspace(0., 1., 145)
        with torch.no_grad():
            actor.phase_weights.fill_(.3)
            out = actor(0, progress, torch.zeros(145,7))
        torch.testing.assert_close(out, torch.full_like(out,.3))
        old = LevelGaitActor.load(ROOT/'evolution/candidates/nb12-level-r1/actor.pt')
        self.assertFalse(old.normalize_basis)

    def test_phases_reuse_cruise_and_mirror_either_start(self):
        right = sequence(10, 'right')
        left = sequence(10, 'left')
        self.assertEqual(sum(p.frames for p in right), 955)
        self.assertEqual([p.stage for p in right], ['start','after_start'] + ['cruise']*6 + ['before_stop','stop'])
        self.assertEqual(right[2].head, right[4].head)
        self.assertTrue(all(a.side != b.side and a.frames == b.frames for a,b in zip(right,left)))
        for args in ((11,'left'), (3,'right'), (True,'left'), (4,'other')):
            with self.assertRaises(ValueError):
                sequence(*args)

    def test_weight_load_and_observation_validation(self):
        actor = LevelGaitActor()
        bad = dict(metadata=actor.metadata() | {'stride_m': .08}, weights=actor.state_dict())
        stream = BytesIO()
        torch.save(bad, stream)
        stream.seek(0)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            LevelGaitActor.load(stream)
        phase = sequence(4,'right')[0]
        for frame, state in ((0, [float('nan')]*7), (phase.frames, [0.]*7), (0, [0.]*6)):
            with self.assertRaises(ValueError):
                actor.predict(phase, frame, state)


class LevelGaitTrainingTests(unittest.TestCase):
    def test_training_reads_both_profiles_preserves_snapshots_and_learns_feedback(self):
        records = read_samples(SAMPLES)
        self.assertEqual(len(records['head']), 4440)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'candidate'
            info = train(path, SAMPLES)
            blob, digest = snapshot(path)
            self.assertEqual(info['model_sha256'], digest)
            self.assertEqual(info['samples_sha256'], sha256(SAMPLES/'samples.json'))
            actor = LevelGaitActor.load(BytesIO(blob))
            phase = sequence(4,'right')[0]
            observation = np.zeros(7)
            initial = actor.predict(phase, 8, observation)
            observation[3] = .02
            self.assertNotEqual(initial.unit, actor.predict(phase, 8, observation).unit)
            with self.assertRaises(FileExistsError):
                train(path,SAMPLES)
            with (path/'actor.pt').open('ab') as out:
                out.write(b'changed')
            with self.assertRaisesRegex(ValueError,'snapshot'):
                snapshot(path)

    def test_incomplete_or_altered_demonstrations_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = json.loads((SAMPLES/'samples.json').read_text())
            (root/'samples.json').write_text(json.dumps(manifest | {'traces':manifest['traces'][:-1]}))
            with self.assertRaisesRegex(ValueError,'incomplete'):
                read_samples(root)
            (root/'samples.json').write_text(json.dumps(manifest))
            (root/manifest['traces'][0]['file']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):
                read_samples(root)


class LevelGaitExecutionTests(unittest.TestCase):
    def test_candidate_entry_point_runs_left_first_and_measures_a_quiet_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = ROOT/'evolution/candidates/nb12-level-r4'
            with patch('builtins.print'):
                status = evaluate_gait([str(candidate),'--replay','--steps','4','--first','left','--reports',tmp])
            self.assertEqual(status,0)
            directory, = Path(tmp).iterdir()
            decision = json.loads((directory/'decision.json').read_text())
            row, = json.loads((directory/'trials.json').read_text())
            self.assertEqual(decision['trials_sha256'],sha256(directory/'trials.json'))
            self.assertEqual([p['side'] for p in row['phases']], ['left','right','left','right'])
            self.assertEqual(row['inference_count'],475)
            self.assertEqual(row['double_support_ticks'],1000)
            self.assertEqual(row['control']['action'],'stop')
            self.assertIsNone(row['control']['stop_reason'])

    def test_training_replay_counts_a_low_post_landing_bounce_only_once(self):
        from artifacts.reports.nb12.demonstrations.collect import CaptureTeacher
        data = json.loads((SAMPLES.parent/'manifest.json').read_text())
        actor = CaptureTeacher(6, 'right', data['profiles']['line-8'])
        row = run_level_gait(actor,6,'right')
        self.assertIsNone(row['failure'])
        self.assertEqual((row['confirmed_steps'],row['double_support_ticks']), (6,1000))
        self.assertTrue(any(f['land_tick']-f['takeoff_tick'] >= 50 and f['peak_m'] < .005
                            for f in row['phases'][-1]['flights']))
        with np.load(SAMPLES/'line-8-6-right.npz', allow_pickle=False) as reference:
            np.testing.assert_allclose(actor.states, reference['state'], atol=1e-10, rtol=0.)
            np.testing.assert_allclose(actor.actions, reference['action'], atol=1e-7, rtol=0.)

    def test_bad_network_output_trips_guardian_before_any_motion_step(self):
        from simulation.motion_env import MotionEnv
        env = MotionEnv('gait-fault')
        actor = unittest.mock.Mock()
        actor.predict.return_value = {'unit':[float('nan')]*12}
        with patch('simulation.level_gait.MotionEnv',return_value=env), self.assertRaises(ValueError):
            run_level_gait(actor,4,'left')
        self.assertEqual(env.steps,500)
        self.assertFalse(env.control_status()['actuation_enabled'])
        self.assertEqual(env.control_status()['action'],'emergency_stop')
