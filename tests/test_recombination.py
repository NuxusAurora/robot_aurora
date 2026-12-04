import json
import tempfile
import unittest
from pathlib import Path
import torch
from core.cerebellum.policy import StandingActor
from evolution.experiments.recombine import recombine

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'evolution/candidates/nb03-20261204T152921Z-c6eb03ec'
CHALLENGER=ROOT/'evolution/candidates/nb03-20261204T152055Z-4ff28dbe'

class RecombinationTests(unittest.TestCase):
    def test_neural_weights_are_the_declared_blend_and_parents_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate=recombine(BASE,CHALLENGER,Path(tmp),.2)
            a,b,c=[StandingActor.load(p/'actor.pt').state_dict() for p in (BASE,CHALLENGER,candidate)]
            for key in a:
                torch.testing.assert_close(c[key],.8*a[key]+.2*b[key])
            manifest=json.loads((candidate/'training.json').read_bytes())
            self.assertEqual(manifest['new_training_decisions'],0)
            self.assertGreater(manifest['policy_weight_change_l2'],0)
            self.assertLessEqual(manifest['export_max_abs_error'],1e-6)

    def test_invalid_fraction_and_identical_parents_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for fraction in (0.,1.,float('nan'),-1.):
                with self.assertRaises(ValueError):
                    recombine(BASE,CHALLENGER,Path(tmp),fraction)
            with self.assertRaisesRegex(ValueError,'identical'):
                recombine(BASE,BASE,Path(tmp),.5)
