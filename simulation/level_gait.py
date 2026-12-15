"""Candidate-only continuous walking on the standard flat G1 scene."""
from contextlib import nullcontext
from dataclasses import replace
import time

from core.cerebellum.protocol import POLICY_PERIOD
from core.evaluator.step_stop_metrics import HOLD_TICKS, TICK_S
from core.evaluator.walking import WalkMeasurements
from core.guardian.safety import SafetyTrip
from core.locomotion.brisk_gait import angular_feedback, valid_clock
from core.locomotion.footsteps import StepSequence, ankle, other
from core.locomotion.level_gait import STEP_FRAMES, STRIDE_M, sequence
from core.locomotion.protocol import MotionCommand, MotionCorrection
from core.locomotion.single_step import body_feedback
from scripts.run_simulation import native_viewer
from simulation.motion_env import MotionEnv
from simulation.single_step import INITIAL_STAND_TICKS, QUIET_TICKS
from simulation.step_stop import ready_to_hold


def run_level_gait(actor, steps, first, *, angles=(0., 0.), viewer=False, on_tick=None):
    phases = sequence(steps, first)
    step_frames = getattr(actor, 'step_frames', STEP_FRAMES)
    extended = getattr(actor, 'uses_angular_feedback', False) is True
    if extended:
        if not valid_clock(step_frames):
            raise ValueError('invalid brisk gait clock')
        phases = [replace(p, frames=p.frames+step_frames-STEP_FRAMES) for p in phases]
    else:
        step_frames = STEP_FRAMES
    counter = StepSequence(steps, first)
    env = MotionEnv('level-gait-candidate', roll_rad=angles[0], pitch_rad=angles[1])
    measure = WalkMeasurements(env)
    failure = None
    interrupted = False
    inference_count = 0
    with (native_viewer(env) if viewer else nullcontext()) as window:
        start = time.monotonic()
        if window is not None:
            with window.lock():
                window.cam.distance = 2.3
                window.cam.azimuth = 150. if extended else 108.
                window.cam.elevation = -9.

        def advance(action=None):
            if window is not None and not window.is_running():
                raise KeyboardInterrupt('viewer closed')
            env.step(correction=action)
            measure.observe(env)
            if on_tick is not None:
                on_tick(env)
            if window is not None and env.steps % 8 == 0:
                with window.lock():
                    window.cam.lookat[:] = (env.data.qpos[0], 0., .70)
                window.sync()
                time.sleep(max(0., start + env.data.time - time.monotonic()))
            return ready_to_hold(env.last_verified_sample.state)

        try:
            env.submit(dict(action='stand', sequence_id=1, parameters=dict(timeout_steps=INITIAL_STAND_TICKS+1)))
            quiet = 0
            for _ in range(INITIAL_STAND_TICKS):
                quiet = quiet + 1 if advance() else 0
            if quiet < QUIET_TICKS:
                raise SafetyTrip('initial stance did not settle')
            env.submit_motion(MotionCommand(action='walk_forward', sequence_id=2,
                timeout_steps=sum(p.frames for p in phases) * POLICY_PERIOD + 1,
                speed=STRIDE_M / (step_frames * POLICY_PERIOD * TICK_S)))
            for phase in phases:
                side = counter.side
                support = other(side)
                start_x = float(ankle(env, side)[0])
                measure.start_step(env, side)
                clear_ticks = flights = 0
                support_lost = cleared = False
                for frame in range(phase.frames):
                    x, *rest = body_feedback(env)
                    sensors = (x - phase.origin_m, *rest)
                    if extended:
                        sensors += angular_feedback(env.last_verified_sample.state)
                    action = MotionCorrection.model_validate(actor.predict(phase, frame, sensors))
                    inference_count += 1
                    for _ in range(POLICY_PERIOD):
                        quiet = quiet + 1 if advance(action) else 0
                        contacts = env.last_verified_sample.state.foot_contact
                        support_lost |= not getattr(contacts, support)
                        if getattr(contacts, side):
                            flights += int(cleared)
                            clear_ticks, cleared = 0, False
                        else:
                            clear_ticks = clear_ticks + 1 if measure.swing_clearance_m >= .005 else 0
                            cleared |= clear_ticks >= 50
                measure.end_step(env)
                if not counter.confirm(flights, contacts.left and contacts.right,
                                       ankle(env, side)[0] - start_x, support_lost):
                    raise SafetyTrip(f'no supported {side} landing at step {counter.completed + 1}')
            if quiet < QUIET_TICKS:
                raise SafetyTrip('insufficient quiet double support before fixed stop')
            env.submit(dict(action='stop', sequence_id=3))
            measure.capture(env)
            for _ in range(HOLD_TICKS):
                advance()
        except (Exception, KeyboardInterrupt) as error:
            if env.guardian.stop_reason is None:
                env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id+1))
            if not isinstance(error, (SafetyTrip, KeyboardInterrupt)):
                raise
            interrupted = isinstance(error, KeyboardInterrupt)
            failure = str(error) or type(error).__name__
    return dict(surface='standard', angles=list(angles), requested_steps=steps, first_foot=first,
                confirmed_steps=counter.completed, interrupted=interrupted, failure=failure,
                inference_count=inference_count, **measure.report(env))
