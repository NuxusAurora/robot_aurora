import copy
import unittest

from core.evaluator.level_gait import assess, cases, decide


def physical_row(case):
    side = case['first_foot']
    phases = []
    for i in range(10):
        start = 500 + i * 800
        flight = dict(takeoff_tick=start+100, land_tick=start+680, clear_ticks=420,
                      peak_m=.019, airborne_dx_m=.16, lead_m=.16, landing_pelvis_x_m=.16*i)
        phases.append(dict(side=side, start_tick=start, end_tick=start+800, support_loss_ticks=0,
                           support_drift_m=.001, ended_airborne=False, flights=[flight]))
        side = 'left' if side == 'right' else 'right'
    return dict(**case, surface='standard', model_sha256='frozen', requested_steps=10, confirmed_steps=10,
                phases=phases, pelvis_dx_m=1.51, pelvis_dy_m=.002, completed_ticks=9500, hold_ticks=1000,
                control=dict(action='stop',stop_reason=None,actuation_enabled=True), double_support_ticks=1000,
                final_ticks=500, hold_drift_m=.001, final_linear=.001, final_angular=.003,
                final_joint=.01, final_tilt=.02, min_height=.73, max_tilt=.10, work_j=90, max_joint_speed=1.5)


class LevelGaitEvaluationTests(unittest.TestCase):
    def test_speed_and_cadence_use_observed_landings(self):
        row = physical_row(cases()[0])
        metrics, reasons = assess(row)
        self.assertFalse(reasons)
        self.assertAlmostEqual(metrics['speed_between_landings_m_s'], .1)
        self.assertAlmostEqual(metrics['cadence_steps_min'], 37.5)
        self.assertEqual(len(metrics['landing_intervals_s']),9)
        row['phases'][2]['flights'][0]['land_tick'] -= 110
        self.assertIn('measured touchdown cadence outside target',assess(row)[1])
        row['phases'][-1]['flights'][0]['landing_pelvis_x_m'] = .1
        self.assertIn('measured forward walking speed below target',assess(row)[1])

    def test_independent_suite_refuses_incomplete_evidence_and_one_bad_stop(self):
        records = [physical_row(c) for c in cases()]
        self.assertTrue(decide(records,'frozen')['passed'])
        for rows in (records[:-1], [records[0]]*len(records)):
            with self.assertRaises(ValueError):
                decide(rows,'frozen')
        with self.assertRaises(ValueError):
            decide(records,'different')
        bad = copy.deepcopy(records)
        bad[-1]['double_support_ticks'] = 999
        self.assertEqual(decide(bad,'frozen')['passed_count'], len(bad)-1)
        self.assertFalse(decide(bad,'frozen')['passed'])
