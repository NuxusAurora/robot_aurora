"""Independent checks on the offline policy transforms and constrained training objective."""
from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import constrained
import retime
import verify
from simulation.jump import JumpActor, PhaseJumpActor
from tests.test_jump_experiment import measured


class ArchivedTrainingTests(unittest.TestCase):
    def test_retiming_respects_network_shape_and_feedback(self):
        original = np.random.default_rng(2421).normal(0, .1, PhaseJumpActor.SHAPE)
        before = original.copy()
        np.testing.assert_array_equal(retime.warp(original, np.zeros(30)), before)
        result = retime.warp(original, np.full(30, .24))
        self.assertIsInstance(JumpActor.from_weights(result), PhaseJumpActor)
        self.assertFalse(np.array_equal(result[:, :100], before[:, :100]))
        np.testing.assert_array_equal(result[:, -4:], before[:, -4:])
        np.testing.assert_array_equal(original, before)

    def test_guided_search_prefers_a_safe_stationary_landing_to_a_fall(self):
        row = measured() | dict(peak_verified_joint_speed_rad_s=1.9, stop_max_linear_m_s=.03,
                                stop_max_angular_rad_s=.12)
        self.assertAlmostEqual(constrained.metrics(row)[0], row['clearance_m']*1000)
        self.assertGreater(constrained.score(row), constrained.score(row | dict(steps=800, safety_trip=True, clearance_m=.25)))
        self.assertGreater(constrained.score(row), constrained.score(row | dict(drift_m=.12, clearance_m=.01)))

    def test_verification_rejects_an_altered_target_before_simulation(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp)
            (copy/'workbench').mkdir()
            for name in ('state.json','request.json','decision.json','actor.npy','training.json'):
                shutil.copyfile(verify.HERE/'workbench'/name, copy/'workbench'/name)
            plan = json.loads((verify.HERE/'acceptance-plan.json').read_bytes())
            (copy/'acceptance-plan.json').write_text(json.dumps(plan | {'min_clearance_m': .005}))
            with patch.object(verify,'HERE',copy), self.assertRaisesRegex(ValueError,'snapshot'):
                verify.verify()


if __name__=='__main__':
    unittest.main()
