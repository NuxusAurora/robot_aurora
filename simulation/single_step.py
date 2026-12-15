"""Run one isolated neural step from quiet stance to a quiet, native captured stop."""
import math

from core.cerebellum.protocol import POLICY_PERIOD
from core.evaluator.step_stop_metrics import HOLD_TICKS, TICK_S
from core.guardian.safety import SafetyTrip
from core.locomotion.protocol import MotionCommand, MotionCorrection
from core.locomotion.single_step import DECISIONS, observation
from simulation.step_stop import ready_to_hold


INITIAL_STAND_TICKS = 500
QUIET_TICKS = 50
MOTION_TICKS = DECISIONS * POLICY_PERIOD


def run_single_step(env, actor, on_tick=None, on_start=None, on_capture=None):
    if env.steps != 0 or env.terrain.spec.kind != 'flat' or env.terrain.spec.friction != .6:
        raise ValueError('single-step experiment requires reset on the standard flat surface')
    if env.guardian.timestep != TICK_S:
        raise ValueError('unexpected physics timestep')

    def advance(correction=None):
        env.step(correction=correction)
        state = env.last_verified_sample.state
        tilt = 2 * math.asin(min(1., math.hypot(*state.orientation[1:3])))
        if state.base_height < .69 or tilt > .30:
            raise SafetyTrip('step exceeded upright envelope')
        if on_tick is not None:
            on_tick(env)
        return ready_to_hold(state)

    try:
        env.submit(dict(action='stand', sequence_id=1, parameters=dict(timeout_steps=INITIAL_STAND_TICKS + 1)))
        quiet = 0
        for _ in range(INITIAL_STAND_TICKS):
            quiet = quiet + 1 if advance() else 0
        if quiet < QUIET_TICKS:
            raise SafetyTrip('initial stance did not settle')
        if on_start is not None:
            on_start(env)
        env.submit_motion(MotionCommand(action='walk_forward', sequence_id=2,
                                        speed=0.03, timeout_steps=MOTION_TICKS + 1))
        quiet = 0
        for decision in range(DECISIONS):
            action = MotionCorrection.model_validate(actor.predict(observation(env, decision)))
            for _ in range(POLICY_PERIOD):
                quiet = quiet + 1 if advance(action) else 0
        if quiet < QUIET_TICKS:
            raise SafetyTrip('insufficient quiet double support before fixed stop')
        env.submit(dict(action='stop', sequence_id=3))
        if on_capture is not None:
            on_capture(env)
        for _ in range(HOLD_TICKS):
            advance()
    except (Exception, KeyboardInterrupt):
        if env.guardian.stop_reason is None:
            env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id + 1))
        raise
