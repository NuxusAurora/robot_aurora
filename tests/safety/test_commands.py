import unittest

from pydantic import ValidationError

from core.interfaces.spinal_command import command_adapter
from tests.safety.fixtures import stand, stop


class CommandTests(unittest.TestCase):
    def test_three_actions_and_duration_endpoints_round_trip(self):
        for raw in (stand(1, 1), stand(2, 15_000), stop(3), stop(4, emergency=True)):
            with self.subTest(raw=raw):
                command = command_adapter.validate_python(raw)
                self.assertEqual(command_adapter.validate_json(command.model_dump_json()).model_dump(), raw)

    def test_unknown_action_raw_targets_and_wrong_fields_rejected(self):
        for raw in (stop(1) | {"action": "walk_forward"}, stop(1) | {"targets": [0.0]},
                    stop(1) | {"parameters": {"timeout_steps": 1}}, stop(1) | {"sequence_id": False},
                    stop(0), stop(-1), stop("1"), stand(1, 1) | {"parameters": {}},
                    {"action": "stand", "sequence_id": 1}, stand(1, 1) | {"parameters": {"torque": 1}}):
            with self.subTest(raw=raw), self.assertRaises(ValidationError):
                command_adapter.validate_python(raw)

    def test_invalid_duration_and_unvalidated_model_copy_rejected(self):
        for value in (0, -1, 15_001, True, 1.2, "5", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                command_adapter.validate_python(stand(1, value))
        good = command_adapter.validate_python(stand(1, 1))
        bad = good.model_copy(update={"parameters": good.parameters.model_copy(update={"timeout_steps": 0})})
        with self.assertRaises(ValidationError):
            command_adapter.validate_python(bad)
