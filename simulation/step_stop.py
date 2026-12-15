"""Guarded MuJoCo handoff from a running neural gait to the native fixed stop."""
import math
from operator import index

import numpy as np

from core.cerebellum.protocol import POLICY_PERIOD
from core.guardian.safety import SafetyTrip
from core.locomotion.phase_policy import PhaseObservation
from core.locomotion.protocol import MotionCommand, MotionCorrection, SCALE
from core.locomotion.stopping import BRAKE_DECISIONS, STAND_TICKS, StopObservation


def approach_request(env, gait, request_step, on_tick=None, *, stop_requested=None, command=None):
    """Run the frozen gait from reset, including requests between policy updates."""
    request_step = index(request_step)
    if command is None:
        command = MotionCommand(action='step_in_place', timeout_steps=15000, sequence_id=1, speed=0.)
    command = MotionCommand.model_validate(command)
    if command.action != 'step_in_place' or env.steps != 0 or not 0 < request_step < command.timeout_steps:
        raise ValueError('expected a request after reset and before the gait deadline')
    env.submit_motion(command)
    previous = np.zeros(12)
    while env.steps < request_step:
        if stop_requested is not None and stop_requested():
            return
        try:
            action = MotionCorrection.model_validate(gait.predict(PhaseObservation.encode(env, previous, env.data.time)))
        except Exception as error:
            env.submit(dict(action='emergency_stop', sequence_id=env.spinal.sequence_id + 1))
            raise SafetyTrip(f'stepping policy failed: {error}') from error
        previous = action.unit
        for _ in range(min(POLICY_PERIOD, request_step - env.steps)):
            if stop_requested is not None and stop_requested():
                return
            env.step(correction=action)
            if on_tick is not None:
                on_tick(env)


def ready_to_hold(state):
    return (state.foot_contact.left and state.foot_contact.right and state.base_height >= .69
            and 2 * math.asin(min(1., math.hypot(*state.orientation[1:3]))) <= .10
            and math.hypot(*state.linear_velocity) <= .05
            and math.hypot(*state.angular_velocity) <= .15
            and max(map(abs, state.joint_velocity)) <= .25)


def settle_from_step(env, policy, on_tick=None, *, before_tick=None):
    """Consume a normal stop request. Return just after the spinal stop captures its target."""
    seq = env.spinal.sequence_id + 1
    # Handoff occurs on the next command boundary. Advancing one tick past it must trip.
    env.submit_motion(MotionCommand(action='settle_from_step', sequence_id=seq,
                                    timeout_steps=BRAKE_DECISIONS * POLICY_PERIOD + 1))
    axes = list(env.spinal.motion_axes)
    neutral = env.model.key_ctrl[env.robot.stand_key, axes]
    try:
        initial = MotionCorrection.from_array((env.data.ctrl[axes] - neutral) / SCALE)
        for decision in range(BRAKE_DECISIONS):
            obs = StopObservation.encode(env.last_verified_sample.state, initial, decision)
            action = policy.predict(obs)
            for _ in range(POLICY_PERIOD):
                if before_tick is not None:
                    before_tick()
                env.step(correction=action)
                if on_tick is not None:
                    on_tick(env)
    except Exception as error:
        if env.guardian.stop_reason is not None:
            raise
        env.submit(dict(action='emergency_stop', sequence_id=seq + 1))
        raise SafetyTrip(f'braking policy failed: {error}') from error

    env.submit(dict(action='stand', sequence_id=seq + 1, parameters=dict(timeout_steps=STAND_TICKS + 1)))
    settled_ticks = 0
    for _ in range(STAND_TICKS):
        if before_tick is not None:
            before_tick()
        env.step()
        if on_tick is not None:
            on_tick(env)
        settled_ticks = settled_ticks + 1 if ready_to_hold(env.last_verified_sample.state) else 0
    if settled_ticks < 50:  # 100 ms of continuous quiet double support before capturing
        env.submit(dict(action='emergency_stop', sequence_id=seq + 2))
        raise SafetyTrip('insufficient settled double support at stop handoff')
    env.submit(dict(action='stop', sequence_id=seq + 2))
