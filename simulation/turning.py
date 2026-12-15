"""Sequence bounded neural pivot cycles against signed IMU heading feedback."""
import math

from core.cerebellum.protocol import POLICY_PERIOD
from core.guardian.safety import SafetyTrip
from core.locomotion.footsteps import FootFrame, other
from core.locomotion.pivot import FRAMES, HALF_FRAMES, MAX_INCREMENT_DEG, PivotFrame
from core.locomotion.protocol import MotionCommand
from simulation.single_step import QUIET_TICKS


def pivot(env, actors, degrees, measure, tick, stopping, first, stride):
    if not math.isfinite(degrees) or not 15 <= abs(degrees) <= 180:
        raise ValueError('turn curriculum covers 15–180 degrees')
    # Each cycle has two separately observed swings. The last cycle uses the measured residual.
    for _ in range(math.ceil(abs(degrees)/MAX_INCREMENT_DEG) + 2):
        before = math.degrees(measure.signed_yaw)
        error = degrees - before
        if abs(error) <= 2 or stopping():
            break
        increment = math.copysign(min(abs(error), MAX_INCREMENT_DEG), error)
        frame = PivotFrame.measure(env)
        env.submit_motion(MotionCommand(action='turn_left' if increment>0 else 'turn_right',
                                        sequence_id=env.spinal.sequence_id+1, timeout_steps=FRAMES*POLICY_PERIOD+1))
        first_swing = 'right' if increment > 0 else 'left'
        for d in range(FRAMES):
            if d % HALF_FRAMES == 0:
                measure.start_swing(env, first_swing if d == 0 else other(first_swing))
            action = actors['pivot'].predict(d, increment, frame.observe(env))
            for _ in range(POLICY_PERIOD):
                tick(action)
            if (d+1) % HALF_FRAMES == 0:
                measure.end_swing(env)
                if stopping():
                    break
                swing = measure.halves[-1]
                if not swing['landed'] or swing['support_loss_ticks'] or swing['max_clear_ticks'] < QUIET_TICKS:
                    raise SafetyTrip('pivot swing did not lift and land with continuous support')
        if not stopping() and (math.degrees(measure.signed_yaw)-before)*math.copysign(1, error) < 1:
            raise SafetyTrip('pivot made insufficient measured angular progress')
    contacts = env.last_verified_sample.state.foot_contact
    if not (contacts.left and contacts.right):
        raise SafetyTrip('pivot did not regain double support')
    env.submit(dict(action='stop', sequence_id=env.spinal.sequence_id+1))
    quiet = 0
    for _ in range(250):
        quiet = quiet+1 if tick() else 0
    if not stopping():
        # Start the trained foot policy at its stationary entry phase, in the new body frame.
        entry = FootFrame.measure(env, first, stride, measure.last_yaw)
        env.submit_motion(MotionCommand(action='step_'+first, sequence_id=env.spinal.sequence_id+1,
                                        timeout_steps=1001))
        for _ in range(100):
            action = actors[first].predict(entry.observe(env, 0))
            for _ in range(POLICY_PERIOD):
                quiet = quiet+1 if tick(action) else 0
    if quiet < QUIET_TICKS:
        raise SafetyTrip('turn did not settle into quiet double support')
    if not stopping() and abs(math.degrees(measure.signed_yaw) - degrees) > 4:
        raise SafetyTrip('turn missed the requested signed angle')
    measure.finish(env, quiet)
