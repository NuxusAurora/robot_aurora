import copy
import unittest

import numpy as np

from core.evaluator.brisk_gait import assess_pair, policy
from core.evaluator.pelvis import pelvis_motion
from tests.test_level_gait_evaluation import physical_row


def paired_fixture():
    spec = policy()
    case = spec['primary'][0]
    rows, traces = {}, {}
    for name, duration, angle, lateral in (('baseline',800,2.,.24), ('candidate',700,1.,.18)):
        row = physical_row(case)
        for i, phase in enumerate(row['phases']):
            start = 500 + duration*i
            phase.update(start_tick=start, end_tick=start+duration)
            phase['flights'][0].update(takeoff_tick=start+100, land_tick=start+duration-100)
        end = row['phases'][-1]['end_tick']
        row.update(completed_ticks=end+1000, model_sha256=spec['baseline_sha256'] if name=='baseline' else 'new')
        trace = np.zeros((end-500, 6))
        trace[:, 0] = np.arange(501, end+1)
        trace[:, 1] = 1.
        trace[77, [1,4,5]] = [np.cos(np.deg2rad(angle/2)), np.sin(np.deg2rad(angle/2)), lateral]
        rows[name], traces[name] = row, trace
    return rows, traces, case


class PelvisMeasurementTests(unittest.TestCase):
    def test_world_euler_wrap_quaternion_sign_and_lateral_peak_to_peak(self):
        yaw = np.deg2rad([178.,179.,-179.,-178.])
        trace = np.zeros((4,6))
        trace[:,0] = [501,502,503,504]
        trace[:,1], trace[:,4] = np.cos(yaw/2), np.sin(yaw/2)
        trace[1,1:5] *= -1.
        trace[:,5] = [-.06,.12,-.08,0.]
        metrics = pelvis_motion(trace)
        self.assertAlmostEqual(metrics['yaw_range_deg'], 4.)
        self.assertAlmostEqual(metrics['lateral_range_m'], .2)
        self.assertEqual((metrics['roll_range_deg'],metrics['pitch_range_deg']), (0.,0.))
        for axis, field in ((2,'roll_range_deg'),(3,'pitch_range_deg')):
            trace[:,1:5] = 0.
            trace[:,1] = 1.
            trace[2,[1,axis]] = np.cos(.05), np.sin(.05)
            self.assertAlmostEqual(pelvis_motion(trace)[field], np.rad2deg(.1))

    def test_missing_physics_ticks_and_invalid_quaternions_are_rejected(self):
        _, traces, _ = paired_fixture()
        trace = traces['candidate']
        for invalid in (trace[:0], trace[::2], trace[::-1], trace*np.nan, trace*.5):
            with self.assertRaises(ValueError):
                pelvis_motion(invalid)


class PairedEvaluatorTests(unittest.TestCase):
    def test_each_condition_requires_measured_speed_pose_and_complete_physical_walk(self):
        rows, traces, case = paired_fixture()
        self.assertTrue(assess_pair(rows,traces,case,'new')['passed'])
        old_speed = rows['candidate']['phases'][-1]['flights'][0]['landing_pelvis_x_m']
        rows['candidate']['phases'][-1]['flights'][0]['landing_pelvis_x_m'] = old_speed * .90
        self.assertIn('paired speed_between_landings_m_s outside limit',assess_pair(rows,traces,case,'new')['reasons'])
        rows['candidate']['phases'][-1]['flights'][0]['landing_pelvis_x_m'] = old_speed
        traces['candidate'][77,1:6] = traces['baseline'][77,1:6]
        rows['candidate']['double_support_ticks'] = 999
        reasons = assess_pair(rows,traces,case,'new')['reasons']
        self.assertIn('paired yaw_range_deg outside limit', reasons)
        self.assertIn('paired lateral_range_m outside limit', reasons)
        self.assertIn('candidate: fixed stop or final quiet double support failed', reasons)

    def test_pair_rejects_another_starting_pose_model_or_partial_trace(self):
        rows, traces, case = paired_fixture()
        with self.assertRaisesRegex(ValueError, 'initial condition'):
            assess_pair(rows,traces,case,'another')
        different = copy.deepcopy(rows)
        different['candidate']['angles'] = [.001,0.]
        with self.assertRaisesRegex(ValueError, 'initial condition'):
            assess_pair(different,traces,case,'new')
        traces['candidate'] = traces['candidate'][1:]
        self.assertIn('candidate: missing active pelvis samples',assess_pair(rows,traces,case,'new')['reasons'])
