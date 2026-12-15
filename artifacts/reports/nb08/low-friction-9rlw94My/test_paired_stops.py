import json
import unittest

from paired_stops import HERE, ROOT, surface_env, surface_trial


class PairedStopTests(unittest.TestCase):
    def test_standard_surface_replays_a_completed_and_a_tripped_transition(self):
        previous = HERE.parent / 'phase-feedback-retry-QkYnQjku'
        actor = ROOT / json.loads((previous / 'frozen.json').read_text())['selected']
        archive = json.loads((previous / 'stop-diagnostics.json').read_text())
        for seconds in (3.6, 5.5):
            with self.subTest(seconds=seconds):
                expected = next(r for r in archive if r['seed'] == 4769000 and r['stop_at_s'] == seconds)
                result = surface_trial((actor, 4769000, round(seconds / .02), .6))
                self.assertEqual(result.pop('friction'), .6)
                self.assertEqual(result, expected)

    def test_contact_solver_uses_the_requested_surface(self):
        for coefficient in (.4, .6):
            with self.subTest(coefficient=coefficient):
                env = surface_env('contact-check', friction=coefficient)
                self.assertEqual({float(c.friction[0]) for c in env.data.contact
                                  if env.robot.floor in c.geom}, {coefficient})
