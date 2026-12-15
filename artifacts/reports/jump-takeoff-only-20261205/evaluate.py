"""Measure the first genuine flight of a guarded G1 jump, through touchdown."""
import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from core.guardian.safety import SafetyTrip
from core.memory.missions import write_json
from simulation.jump import JumpActor, has_body_ground_support
from simulation.motion_env import MotionEnv

STAND_TICKS = 250
ACTION_TICKS = 1000
MIN_AIR_TICKS = 10
MIN_COM_RISE_M = .0005
TARGET_M = .25
HOLDOUT_SEEDS = (4359, 7681, 9653, 70901, 70913, 70921, 70931, 70949)


def rollout(actor, seed, observer=None):
    """Keep the verified prefix only. Falls after takeoff do not retract its evidence."""
    pitch = np.random.default_rng(seed).uniform(-.001, .001)
    env = MotionEnv(f'takeoff-{seed}', pitch_rad=pitch)
    supports = list(env.robot.foot_geoms)
    radii = env.model.geom_size[supports, 0]
    pelvis = env.robot.pelvis
    dt = env.model.opt.timestep
    wrench = np.empty(6)
    start = last_step = air_ticks = clear_ticks = 0
    initial_z = float(env.data.subtree_com[pelvis, 2])
    takeoff_z = peak_z = takeoff_vz = peak_gap = pre_takeoff_vz = 0.
    result = dict(seed=seed, confirmed=False, takeoff_step=None, takeoff_vz_m_s=None,
                  air_ms=0., clearance_m=0., com_rise_m=0., first_body_contact=None,
                  trip_reason=None, verified_steps=0, ended='action_window',
                  highest_raw_flight=None)
    if observer is not None:
        observer(env)
    try:
        for tick in range(STAND_TICKS + ACTION_TICKS):
            if tick < STAND_TICKS:
                env.step()
            else:
                if tick == STAND_TICKS:
                    state = env.last_verified_sample.state
                    if not ((state.foot_contact.left and state.foot_contact.right)
                            and np.linalg.norm(state.linear_velocity) < .05
                            and np.linalg.norm(state.angular_velocity) < .15):
                        result['ended'] = 'start_unstable'
                        break
                    env.submit_motion(dict(action='jump_in_place', sequence_id=1, timeout_steps=ACTION_TICKS + 1))
                if (tick - STAND_TICKS) % 10 == 0:
                    correction = actor.predict((tick - STAND_TICKS) / ACTION_TICKS, env.last_verified_sample.state)
                env.step(correction=correction)
            last_step = env.last_verified_sample.step
            if observer is not None:
                observer(env)
            if has_body_ground_support(env, wrench):
                result.update(first_body_contact=last_step, ended='body_contact')
                break
            if tick < STAND_TICKS:
                continue
            mujoco.mj_subtreeVel(env.model, env.data)
            position = env.data.subtree_com[pelvis, 2]
            vz = float(env.data.subtree_linvel[pelvis, 2])
            contacts = env.last_verified_sample.state.foot_contact
            if contacts.left or contacts.right:
                if result['confirmed']:
                    result['ended'] = 'foot_touchdown'
                    break
                air_ticks = clear_ticks = 0
                pre_takeoff_vz = max(pre_takeoff_vz, vz)
                continue
            if air_ticks == 0:
                start, takeoff_z, takeoff_vz = last_step, position, vz
                peak_z, peak_gap = position, 0.
            air_ticks += 1
            gap = float(np.min(env.data.geom_xpos[supports, 2] - radii))
            peak_gap, peak_z = max(peak_gap, gap), max(peak_z, position)
            clear_ticks = clear_ticks + 1 if gap > .001 else 0
            if clear_ticks < MIN_AIR_TICKS and not result['confirmed']:
                continue
            flight = dict(takeoff_step=start, takeoff_vz_m_s=takeoff_vz,
                          air_ms=air_ticks * dt * 1000, clearance_m=peak_gap,
                          com_rise_m=float(peak_z - takeoff_z),
                          takeoff_com_z_m=float(takeoff_z), apex_com_z_m=float(peak_z))
            highest = result['highest_raw_flight']
            if highest is None or flight['clearance_m'] >= highest['clearance_m']:
                result['highest_raw_flight'] = flight
            if takeoff_vz > 0. and flight['com_rise_m'] >= MIN_COM_RISE_M:
                result.update(flight, confirmed=True)
    except SafetyTrip as exc:
        result.update(ended='guardian', trip_reason=str(exc))
    result.update(verified_steps=last_step, max_ground_upward_m_s=pre_takeoff_vz,
                  mass_kg=float(mujoco.mj_getTotalmass(env.model)), initial_com_z_m=initial_z)
    return result


def evaluate(path, digest, output):
    if output.exists():
        raise FileExistsError(output)
    actor = JumpActor.load(path, digest)
    rows = [rollout(actor, seed) for seed in HOLDOUT_SEEDS]
    decision = dict(weights_sha256=digest, target_m=TARGET_M, min_com_rise_m=MIN_COM_RISE_M,
                    confirmed_trials=sum(row['confirmed'] for row in rows),
                    target_trials=sum(row['confirmed'] and row['clearance_m'] >= TARGET_M
                                      for row in rows), trials=rows)
    write_json(output, decision)
    return decision


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('digest')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    evaluate(**vars(args))
