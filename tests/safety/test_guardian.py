import unittest

from pydantic import ValidationError

from core.guardian.safety import Guardian, JointLimits, SafetyTrip
from core.interfaces.spinal_command import command_adapter
from tests.safety.fixtures import joint_state, stand, stop


class GuardianTests(unittest.TestCase):
    def setUp(self):
        self.limit = JointLimits(name="hinge", position_rad=(-1.2, 1.2), target_rad=(-1., 1.),
                                 velocity_rad_s=2., torque_nm=(-5., 5.), stiffness=100., damping=1.)

    def guard(self):
        return Guardian((self.limit,), .002)

    def test_limit_definition_fails_closed(self):
        for changes in ({"position_rad": (1.0, -1.0)}, {"target_rad": (-1.3, 1.0)},
                        {"velocity_rad_s": 0.}, {"velocity_rad_s": float("inf")},
                        {"torque_nm": (1.0, 2.0)}, {"stiffness": 0.0}, {"damping": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                JointLimits.model_validate(self.limit.model_dump() | changes)
        for timestep in (0., float("nan"), float("inf")):
            with self.subTest(timestep=timestep), self.assertRaises(ValueError):
                Guardian((self.limit,), timestep)

    def test_inclusive_bounds_for_measured_and_commanded_values(self):
        guard = self.guard()
        guard.check_feedback(joint_state((1.2,), (-2.,)), (-5.,))
        guard.check_feedback(joint_state((-1.2,), (2.,)), (5.,))
        for sign in (1, -1):
            guard.authorize(0, joint_state((float(sign),), (0.,)), (0.,), (sign * .998,), (float(sign),))
        self.assertIsNone(guard.stop_reason)

    def test_feedback_uses_the_speed_bound_of_each_joint(self):
        knee = self.limit.model_copy(update={"name": "knee", "velocity_rad_s": 20.})
        ankle = self.limit.model_copy(update={"name": "ankle", "velocity_rad_s": 30.})
        guard = Guardian((knee, ankle), .002)
        guard.check_feedback(joint_state((0., 0.), (20., -30.)), (0., 0.))
        with self.assertRaisesRegex(SafetyTrip, "velocity outside range: knee"):
            guard.check_feedback(joint_state((0., 0.), (20.001, 20.001)), (0., 0.))

    def test_invalid_feedback_trips_independently_of_controller(self):
        for pos, vel, torque, reason in (((1.201,), (0.,), (0.,), "position"),
                                         ((0.,), (-2.001,), (0.,), "velocity"),
                                         ((0.,), (0.,), (5.01,), "torque"),
                                         ((0.,), (0.,), (float("nan"),), "torque"),
                                         ((0.,), (0.,), (), "dimension")):
            with self.subTest(reason=reason), self.assertRaisesRegex(SafetyTrip, reason):
                self.guard().check_feedback(joint_state(pos, vel), torque)

    def test_unsafe_proposals_vetoed_before_actuation(self):
        for targets, previous, position, reason in (((float("nan"),), (0.,), (0.,), "target"),
                                                   ((float("inf"),), (0.,), (0.,), "target"),
                                                   ((1.001,), (1.,), (1.,), "target"),
                                                   ((-.003,), (0.,), (0.,), "rate"),
                                                   ((), (0.,), (0.,), "dimension"),
                                                   ((0.,), (0.,), (.06,), "requested torque")):
            with self.subTest(reason=reason):
                guard = self.guard()
                with self.assertRaisesRegex(SafetyTrip, reason):
                    guard.authorize(0, joint_state(position), (0.,), previous, targets)
                with self.assertRaisesRegex(SafetyTrip, reason):
                    guard.authorize(1, joint_state(), (0.,), (0.,), (0.,))

    def test_watchdog_uses_exact_step_boundary_and_preserves_first_fault(self):
        guard = self.guard()
        guard.watch(command_adapter.validate_python(stand(1, 2)), 7)
        guard.check_clock(8)
        with self.assertRaisesRegex(SafetyTrip, "timeout at step 9"):
            guard.check_clock(9)
        guard.latch("later fault")
        with self.assertRaisesRegex(SafetyTrip, "timeout at step 9"):
            guard.watch(command_adapter.validate_python(stop(2)), 9)

    def test_explicit_stop_latches_guardian_without_a_spinal_controller(self):
        guard = self.guard()
        guard.watch(command_adapter.validate_python(stop(1, emergency=True)), 0)
        with self.assertRaisesRegex(SafetyTrip, "emergency_stop requested"):
            guard.authorize(0, joint_state(), (0.,), (0.,), (0.,))
