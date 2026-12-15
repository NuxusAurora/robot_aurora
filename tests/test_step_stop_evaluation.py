import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from core.locomotion.phase_policy import PhaseActor
from core.evaluator.step_stop_metrics import Measurements
from core.locomotion.stopping import StopActor
from core.memory.registry import sha256
from scripts import evaluate_step_stop as evaluation
from simulation.motion_env import MotionEnv


class StopEvaluatorTests(unittest.TestCase):
    @staticmethod
    def rows():
        return [dict(split=split, seed=seed, friction=mu, request_step=step,
                     passed=True, final_control={'stop_reason': None},
                     entry={'support': ('double', 'right_airborne', 'left_airborne')[i % 3]})
                for i, (split, seed, mu, step) in enumerate(evaluation.suite())]

    def test_acceptance_checks_exact_cases_and_real_swing_coverage_per_ground(self):
        rows = self.rows()
        self.assertEqual(len(rows), 72)
        self.assertTrue(evaluation.qualification(rows)[0])
        for incomplete in ([], rows[1:], [rows[1], *rows[1:]], [*rows, rows[0]]):
            self.assertFalse(evaluation.qualification(incomplete)[0])
        rows[0]['passed'] = False
        self.assertFalse(evaluation.qualification(rows)[0])
        for row in rows:
            row['passed'] = True
            if row['friction'] == .4:
                row['entry'] = {'support': 'double'}
        self.assertFalse(evaluation.qualification(rows)[0])

    def test_measures_excursions_and_one_tick_of_lost_contact_during_hold(self):
        env = MotionEnv('hold-metrics')
        m = Measurements()
        m.capture_xy = env.data.qpos[:2].copy()
        sample = env.last_verified_sample
        feet = sample.state.foot_contact.model_copy(update={'right': False})
        env.last_verified_sample = sample.model_copy(update={'state': sample.state.model_copy(update={'foot_contact': feet})})
        m.observe(env)
        env.last_verified_sample = sample
        for _ in range(500):
            m.observe(env)
        state = sample.state.model_copy(update={'linear_velocity': (.031, 0., 0.)})
        env.last_verified_sample = sample.model_copy(update={'state': state})
        env.data.qpos[0] += .016
        m.observe(env)
        env.last_verified_sample = sample
        env.data.qpos[0] -= .016
        for _ in range(498):
            m.observe(env)
        self.assertEqual((m.hold_ticks, m.contact_ticks, m.final_ticks), (1000, 999, 500))
        self.assertEqual(len(m.hold_failures()), 3)
        self.assertAlmostEqual(m.final_linear, .031)

    def test_fall_aborts_the_physics(self):
        env = MotionEnv('fall-audit')
        m = Measurements()
        sample = env.last_verified_sample
        env.last_verified_sample = sample.model_copy(update={'state': sample.state.model_copy(update={'base_height': .68})})
        with self.assertRaisesRegex(evaluation.SafetyTrip, 'fall'):
            m.observe(env)
        self.assertFalse(env.control_status()['actuation_enabled'])

    def test_rejection_exit_and_mid_evaluation_artifact_change(self):
        for change in (False, True):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                gait, stop = root / 'gait.pt', root / 'stop.pt'
                PhaseActor().save(gait)
                StopActor().save(stop, sha256(gait))
                def evaluate(worker, cases):
                    rows = self.rows()
                    rows[-1]['passed'] = False
                    if change:
                        stop.write_bytes(b'changed during evaluation')
                    return rows
                with patch.object(evaluation, 'ProcessPoolExecutor') as pool, redirect_stdout(io.StringIO()):
                    pool.return_value.__enter__.return_value.map.side_effect = evaluate
                    args = [str(gait), str(stop), '--reports', str(root)]
                    if change:
                        with self.assertRaisesRegex(RuntimeError, 'weights changed'):
                            evaluation.main(args)
                        self.assertFalse(list(root.rglob('summary.json')))
                    else:
                        with self.assertRaises(SystemExit) as rejected:
                            evaluation.main(args)
                        self.assertEqual(rejected.exception.code, 2)
                        result = json.loads(next(root.rglob('summary.json')).read_text())
                        self.assertFalse(result['qualified'])
                        self.assertEqual(result['passed'], 71)
