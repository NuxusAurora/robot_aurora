import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from squat_metrics import FRAME, JumpActor, PARENT, PARENT_SHA, STAND_TICKS, measure, replay
from train_squat import (DEVELOPMENT, HOLDOUT, OBJECTIVES, TRAIN, change_release, late_push_template,
                         mutate, rank, repair_rank, retime_extension, smooth_push, template)
from replay_video import ass_time, chart, phase_label, subtitles
from reachable_reference import refit
from fit_push import apply as apply_fit, correction, features, margins


def example():
    frames = np.zeros(136, dtype=FRAME)
    frames['step'] = STAND_TICKS + np.arange(len(frames))
    for field, bottom, release in [('com_z', .635, .690), ('pelvis_z', .72, .79),
                                   ('hip', -.43, -.08), ('knee', .82, .19)]:
        initial = {'com_z':.69, 'pelvis_z':.79}.get(field, 0.)
        line = np.interp(np.arange(len(frames)), [0, 60, 110], [initial, bottom, release])
        frames[field] = line if line.ndim == frames[field].ndim else line[:, None]
    frames['hip_speed'][61:111] = .7
    frames['knee_speed'][61:111] = -.9
    frames['com_vz'][61:111] = .2
    frames['positive_power_w'][61:111] = [13., 29., 8.]
    frames['loads'][:111] = 80.
    frames['loads'][100:111, ::2] = 0.  # Heel release in the last part of extension.
    frames['sole_gap'][111:] = .004
    return frames, dict(mass_kg=33., confirmed=True, takeoff_step=STAND_TICKS+111,
                        first_body_contact=None, apex_com_z_m=.695)


class SquatTechniqueTests(unittest.TestCase):
    def test_whole_foot_squat_and_timed_heel_release_pass(self):
        frames, flight = example()
        result = measure(frames, flight, connected=True)
        self.assertEqual(result['reasons'], [])
        self.assertTrue(result['passed'])
        self.assertEqual(result['bottom_step'], STAND_TICKS+60)
        self.assertAlmostEqual(result['push_rise'], .055)
        self.assertAlmostEqual(result['leg_work_share'], .84)

    def test_toe_bounce_and_one_unloaded_foot_each_fail(self):
        for zones in ([0, 2], [0, 1]):
            with self.subTest(zones=zones):
                frames, flight = example()
                frames['loads'][:, zones] = 0.
                result = measure(frames, flight)
                self.assertFalse(result['passed'])
                self.assertIn('bottom_whole_foot', result['reasons'])

    def test_false_crouch_during_fall_cannot_score_or_be_spliced_onto_a_later_hop(self):
        frames, flight = example()
        result = measure(frames, flight | {'first_body_contact':STAND_TICKS+35})
        self.assertFalse(result['passed'])
        self.assertLess(result['bottom_step'], STAND_TICKS+35)
        frames['loads'][15:24] = 0.
        frames['sole_gap'][15:24] = .003
        self.assertIn('first_upward_flight', measure(frames, flight)['reasons'])

    def test_load_chatter_is_distinct_from_a_second_hop(self):
        frames, flight = example()
        frames['loads'][90] = 0.
        frames['sole_gap'][90] = .00002
        self.assertTrue(measure(frames, flight)['passed'])

    def test_tucking_in_flight_cannot_supply_grounded_extension(self):
        frames, flight = example()
        frames['knee'][60:111, 0] = .82
        frames['hip_speed'][61:111, 0] = 0.
        result = measure(frames, flight)
        self.assertIn('knee_extension', result['reasons'])
        self.assertIn('coordinated_extension_s', result['reasons'])

    def test_separate_ankle_hop_after_standing_back_up_is_excluded(self):
        frames, flight = example()
        # Add 140 ms of quiet support before a genuine ankle-powered flight.
        idle = np.repeat(frames[110:111], 70)
        idle['hip_speed'] = idle['knee_speed'] = 0.
        idle['positive_power_w'] = [0., 0., 1000.]
        frames = np.concatenate((frames[:111], idle, frames[111:]))
        frames['step'] = np.arange(len(frames)) + STAND_TICKS
        result = measure(frames, flight | dict(takeoff_step=flight['takeoff_step']+70), connected=True)
        self.assertIn('late_extension_s', result['reasons'])
        self.assertIn('leg_work_share', result['reasons'])

    def test_old_certified_flight_does_not_pass_the_squat_test(self):
        row = replay(JumpActor.load(PARENT, PARENT_SHA).weights, TRAIN)
        self.assertTrue(row['flight']['confirmed'])
        self.assertFalse(row['technique']['passed'])
        self.assertIn('hip_extension', row['technique']['reasons'])
        self.assertIn('descent_whole_foot', row['technique']['reasons'])

    def test_refitting_a_far_reaching_request_preserves_the_measured_reference_flight(self):
        weights = JumpActor.load(PARENT, PARENT_SHA).weights
        near = refit(weights, TRAIN)
        a, b = (replay(w, TRAIN, connected=True) for w in (weights, near))
        self.assertGreater(np.max(np.abs(near-weights)), .05)
        self.assertEqual(a['flight']['takeoff_step'], b['flight']['takeoff_step'])
        self.assertAlmostEqual(a['flight']['clearance_m'], b['flight']['clearance_m'], places=7)

    def test_search_uses_existing_weight_format_and_separate_seeds(self):
        self.assertEqual(len(set((TRAIN, *DEVELOPMENT, *HOLDOUT))), 1+len(DEVELOPMENT)+len(HOLDOUT))
        a = template(np.random.default_rng(76))
        row = dict(technique=dict(bottom_step=700, last_support_step=999), flight=dict(takeoff_step=None))
        w = mutate(a, row, np.random.default_rng(91), .1, 1)
        self.assertFalse(np.shares_memory(a, w))
        self.assertTrue(np.array_equal(a, template(np.random.default_rng(76))))
        self.assertIsNotNone(JumpActor.from_weights(w))
        late = late_push_template(np.random.default_rng(76))
        for maker in (mutate, smooth_push, change_release):
            w = maker(late, row, np.random.default_rng(81), .14, 1)
            self.assertFalse(np.shares_memory(late, w))
            self.assertIsNotNone(JumpActor.from_weights(w))
        w = retime_extension(late, row, np.random.default_rng(19), 1.)
        self.assertFalse(np.array_equal(w, late))
        self.assertIsNotNone(JumpActor.from_weights(w))

    def test_technique_takes_priority_over_more_clearance(self):
        frames, flight = example()
        good = dict(technique=measure(frames, flight), flight=flight | dict(clearance_m=.002, com_rise_m=.0006))
        frames['loads'][:95, ::2] = 0.
        poor = dict(technique=measure(frames, flight), flight=flight | dict(clearance_m=.20, com_rise_m=.07))
        for objective in OBJECTIVES:
            self.assertGreater(rank(good, objective), rank(poor, objective))
            self.assertGreater(repair_rank(good, objective), repair_rank(poor, objective))

    def test_video_landmarks_and_chart_use_the_measured_trial(self):
        frames, flight = example()
        flight.update(ended='foot_touchdown', verified_steps=int(frames['step'][-1]))
        m = measure(frames, flight, connected=True)
        self.assertEqual(ass_time(50), '0:00:01.00')
        self.assertEqual(phase_label(m['bottom_step'], m, flight), '下蹲最低点')
        self.assertEqual(phase_label(flight['takeoff_step'], m, flight), '双脚腾空')
        self.assertEqual(phase_label(flight['verified_steps'], m, flight), '首次触地')
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = dict(technique=m, flight=flight)
            subtitles([STAND_TICKS-1, STAND_TICKS, flight['takeoff_step']], frames, row, folder/'titles.ass')
            self.assertIn('双脚腾空', (folder/'titles.ass').read_text())
            for name in ('squat', 'previous'):
                np.savez(folder/f'{name}-trace.npz', frames=frames)
                (folder/f'{name}.json').write_text(json.dumps(dict(trials=[row])))
            chart(folder, folder/'plot.html')
            self.assertIn('全身重心相对站姿', (folder/'plot.html').read_text())

    def test_local_fit_reduces_a_deficit_and_preserves_parent_weights(self):
        jacobian = np.array([[.16,-.04],[.01,.12]])
        center = np.array([.72,1.14])
        delta = correction(jacobian,center)
        self.assertTrue(np.all(center + jacobian@delta >= 1.))
        frames, flight = example()
        row = dict(technique=measure(frames, flight, connected=True),
                   flight=flight | dict(clearance_m=.004, com_rise_m=.002))
        basis = features(row, 1)
        w = late_push_template(np.random.default_rng(63))
        updated = apply_fit(w,basis,np.ones(3*len(basis)),.02)
        self.assertFalse(np.shares_memory(w,updated))
        self.assertTrue(np.min(margins(row)) >= 1.)
        self.assertTrue(np.min(margins(row, terminal=True)) >= 1.)
        self.assertEqual(features(row, 1, terminal=True).shape, basis.shape)


if __name__ == '__main__':
    unittest.main()
