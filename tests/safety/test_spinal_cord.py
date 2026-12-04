import unittest

from core.interfaces.spinal_command import command_adapter
from core.spinal_cord.controller import SpinalCord
from tests.safety.fixtures import joint_state, stand, stop


class SpinalCordTests(unittest.TestCase):
    def setUp(self):
        self.spinal = SpinalCord((0.0, 0.0))
        self.state = joint_state((0.06, -0.03), (0.0, 0.0))

    def select(self, raw):
        self.spinal.select(command_adapter.validate_python(raw), self.state)

    def test_stop_holds_one_snapshot_and_stand_returns_to_keyframe(self):
        self.assertEqual(self.spinal.action, "stop")
        self.select(stop(1))
        self.assertEqual(self.spinal.propose((0., 0.), .01), (.01, -.01))
        self.assertEqual(self.spinal.propose((.055, -.03), .01), self.state.joint_position)
        self.state = joint_state((.08, -.08), (0., 0.))
        self.assertEqual(self.spinal.propose((.06, -.03), .01), (.06, -.03))
        self.select(stand(2, 10))
        self.assertEqual(self.spinal.action, "stand")
        self.assertEqual(self.spinal.propose((.005, -.005), .01), (0.0, 0.0))

    def test_duplicate_and_old_sequences_cannot_change_action(self):
        self.select(stand(3, 10))
        for seq in (3, 2):
            with self.assertRaisesRegex(ValueError, "sequence_id"):
                self.select(stop(seq))
        self.assertEqual((self.spinal.action, self.spinal.sequence_id), ("stand", 3))

    def test_slew_limiting_does_not_hide_an_invalid_fixed_target(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonfinite"):
                SpinalCord((value,)).propose((0.,), .002)

    def test_emergency_stop_preempts_even_with_an_old_sequence(self):
        self.select(stand(10, 100))
        self.select(stop(1, emergency=True))
        self.select(stop(1, emergency=True))
        self.assertEqual((self.spinal.action, self.spinal.sequence_id), ("emergency_stop", 10))
        with self.assertRaisesRegex(ValueError, "latched"):
            self.select(stand(11, 100))
        with self.assertRaisesRegex(ValueError, "latched"):
            self.spinal.propose((0., 0.), .002)
