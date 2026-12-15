import unittest

from finalist import HERE, ROOT, check_seeds, load, measured_trial


class FinalistSelectionTests(unittest.TestCase):
    def test_speed_observer_reproduces_independent_neural_trial(self):
        actor = ROOT / load(HERE / 'qs-a-frozen.json')['actor']
        expected = load(HERE / 'qs-a-screen.json')[0]
        result = measured_trial((actor, expected['seed']))
        self.assertEqual({key: result[key] for key in expected}, expected)
        self.assertGreater(result['peak_speed_rad_s'], 0.)
        self.assertLessEqual(result['peak_speed_rad_s'], 2.)
        self.assertLessEqual(result['peak_step'], result['steps'])

    def test_rejects_short_repeated_or_out_of_order_blocks(self):
        check_seeds([{'seed': 11}, {'seed': 12}], [11, 12])
        for seeds in ([11], [11, 11], [12, 11]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, 'seed block'):
                check_seeds([{'seed': s} for s in seeds], [11, 12])
