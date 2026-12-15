from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core.locomotion.brisk_gait import BriskGaitActor, angular_feedback
from core.locomotion.level_gait import sequence
from core.memory.registry import sha256
from evolution.experiments.brisk_gait_teacher import BriskTeacher, Profile
from evolution.training.brisk_gait import read_samples, train
from scripts.evaluate_brisk_gait import main as evaluate
from simulation.level_gait import run_level_gait


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'artifacts/reports/nb13'
CANDIDATE = ROOT/'evolution/candidates/nb13-brisk-r1'


class BriskActorTests(unittest.TestCase):
    def test_clock_observations_and_weight_metadata_are_validated(self):
        for bad in (66,80,True,70.0):
            with self.assertRaises(ValueError):
                BriskGaitActor(bad)
        with self.assertRaisesRegex(ValueError, 'clock'):
            run_level_gait(SimpleNamespace(uses_angular_feedback=True, step_frames=60),4,'left')
        actor = BriskGaitActor(70)
        phase = sequence(4, 'left')[0]
        for state in ([0.]*7, [float('nan')]*10):
            with self.assertRaises(ValueError):
                actor.predict(phase, 0, state)
        bad = dict(metadata=actor.metadata() | dict(extra_sensors=['roll','wy','wz']), weights=actor.state_dict())
        stream = BytesIO()
        torch.save(bad, stream)
        stream.seek(0)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            BriskGaitActor.load(stream)

    def test_frozen_model_responds_to_each_extra_physical_sensor(self):
        yaw = .12
        s = SimpleNamespace(orientation=(np.cos(yaw/2),0.,0.,np.sin(yaw/2)), angular_velocity=(.7,-.2,.3))
        np.testing.assert_allclose(angular_feedback(s), (yaw,-.2,.3))
        actor = BriskGaitActor.load(CANDIDATE/'actor.pt')
        phase = sequence(6, 'right')[2]
        zero = actor.predict(phase, 18, np.zeros(10)).unit
        for channel in (7,8,9):
            observation = np.zeros(10)
            observation[channel] = .02
            self.assertFalse(np.allclose(zero, actor.predict(phase, 18, observation).unit))


class BriskTrainingTests(unittest.TestCase):
    def test_teacher_reconstructs_a_short_guarded_trace_and_excludes_ten_steps(self):
        p = Profile(**json.loads((REPORT/'profile-r1.json').read_bytes()))
        for steps, profile in ((10,p), (4,replace(p,step_frames=66))):
            with self.assertRaises(ValueError):
                BriskTeacher(steps, 'left', profile)
        teacher = BriskTeacher(4, 'left', p)
        row = run_level_gait(teacher, 4, 'left')
        self.assertEqual((row['confirmed_steps'], row['double_support_ticks']), (4,1000))
        trace = json.loads((REPORT/'samples-r1/samples.json').read_bytes())['traces'][0]
        samples = teacher.samples(trace['seed'])
        with np.load(REPORT/'samples-r1'/trace['file'], allow_pickle=False) as archive:
            for name in samples:
                np.testing.assert_allclose(samples[name], archive[name], rtol=0., atol=1e-10)

    def test_training_reproduces_weights_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'new'
            result = train(dest, REPORT/'samples-r1')
            self.assertEqual(result['model_sha256'], sha256(CANDIDATE/'actor.pt'))
            self.assertEqual(result['observed_frames'], 2020)
            with self.assertRaises(FileExistsError):
                train(dest, REPORT/'samples-r1')

    def test_training_rejects_an_incomplete_or_mismatched_corpus(self):
        manifest = json.loads((REPORT/'samples-r1/samples.json').read_bytes())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            path = folder/'samples.json'
            path.write_text(json.dumps(manifest | dict(traces=manifest['traces'][:-1])))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                read_samples(folder)
            path.write_text(json.dumps(manifest))
            (folder/manifest['traces'][0]['file']).write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                read_samples(folder)


class BriskReplayTests(unittest.TestCase):
    def test_normal_replay_checks_both_frozen_models_and_every_active_tick(self):
        with tempfile.TemporaryDirectory() as folder, patch('builtins.print'):
            self.assertEqual(evaluate([str(CANDIDATE),'--replay','--first','left','--reports',folder]), 0)
            output, = Path(folder).iterdir()
            result = json.loads((output/'decision.json').read_bytes())
            self.assertTrue(result['passed'])
            self.assertEqual(result['trials_sha256'], sha256(output/'trials.json'))
            record, = json.loads((output/'trials.json').read_bytes())
            self.assertEqual(record['trace_sha256'], sha256(output/record['trace_file']))
            with np.load(output/record['trace_file'], allow_pickle=False) as trace:
                self.assertEqual((len(trace['baseline']),len(trace['candidate'])), (9550,8550))
            for row in record['rows'].values():
                self.assertEqual((row['first_foot'],row['double_support_ticks']), ('left',1000))
                self.assertIsNone(row['control']['stop_reason'])
