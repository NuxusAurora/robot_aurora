"""Compare protected G1 jump telemetry with a pinned Unitree URDF by joint name."""
import argparse
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np

HERE = Path(__file__).resolve().parent
JUMP_REPORT = HERE.parent / 'jump-video-reproduction-20261205'
sys.path.insert(0, str(JUMP_REPORT))

from fit import BASELINE, BASELINE_HASH, TRAINING_SEED
from measure import JumpActor, measure
from core.guardian.safety import MAX_TARGET_SPEED
from core.memory.missions import write_json
from core.memory.registry import sha256

URDF_COMMIT = '7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74'
URDF_FILE = 'robots/g1_description/g1_29dof_rev_1_0.urdf'
URDF_SHA256 = 'c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8'


def load_reference(path):
    if sha256(path) != URDF_SHA256:
        raise ValueError('Unitree URDF does not match the pinned source')
    joints = {}
    for joint in ElementTree.parse(path).getroot().findall('joint'):
        if joint.attrib['type'] != 'revolute':
            continue
        name = joint.attrib['name']
        limits = joint.find('limit')
        if limits is None:
            raise ValueError(f'missing limits for {name}')
        lo, hi, speed, effort = (float(limits.attrib[key]) for key in ('lower', 'upper', 'velocity', 'effort'))
        if name in joints or not all(map(math.isfinite, (lo, hi, speed, effort))) or not (lo < hi and speed > 0 and effort > 0):
            raise ValueError(f'invalid limits for {name}')
        joints[name] = dict(position_rad=[lo, hi], velocity_rad_s=speed, effort_nm=effort)
    return joints


def compare_samples(position, velocity, effort, bounds):
    lower, upper = np.asarray([joint['position_rad'] for joint in bounds]).T
    max_velocity = [joint['velocity_rad_s'] for joint in bounds]
    max_effort = [joint['effort_nm'] for joint in bounds]
    tol = 1e-9
    exceeded_position = (position < lower - tol) | (position > upper + tol)
    exceeded_velocity = np.abs(velocity) > np.asarray(max_velocity) + tol
    exceeded_effort = np.abs(effort) > np.asarray(max_effort) + tol
    exceeded_any = exceeded_position | exceeded_velocity | exceeded_effort
    return dict(
        exceeding_position_samples=np.count_nonzero(exceeded_position, axis=0).tolist(),
        exceeding_velocity_samples=np.count_nonzero(exceeded_velocity, axis=0).tolist(),
        exceeding_effort_samples=np.count_nonzero(exceeded_effort, axis=0).tolist(),
        exceeding_frames=int(np.count_nonzero(np.any(exceeded_any, axis=1))),
        measured_peak_rad_s=np.max(np.abs(velocity), axis=0).tolist(),
        measured_peak_nm=np.max(np.abs(effort), axis=0).tolist(),
    )


def replay(path, digest, bounds, *, platforms):
    env = None
    position, velocity, effort = [], [], []

    def collect(current):
        nonlocal env
        env = current
        state = current.last_verified_sample.state
        position.append(state.joint_position)
        velocity.append(state.joint_velocity)
        effort.append(current.data.actuator_force.copy())

    outcome = measure(JumpActor.load(path, digest), TRAINING_SEED, platforms=platforms, observer=collect)
    names = [limit.name for limit in env.robot.limits]
    if set(names) != set(bounds):
        raise ValueError('Unitree URDF does not match the pinned MuJoCo actuator names')
    result = compare_samples(np.array(position), np.array(velocity), np.array(effort), [bounds[name] for name in names])
    per_joint = {name: {metric: values[i] for metric, values in result.items() if metric != 'exceeding_frames'}
                 for i, name in enumerate(names)}
    rejected_state = None
    if env.steps > env.last_verified_sample.step:
        rejected_state = dict(step=env.steps, max_joint_speed_rad_s=float(np.max(np.abs(env.data.qvel[env.robot.dof_indices]))),
                              velocity_violations=[])
        for limit, value in zip(env.robot.limits, env.data.qvel[env.robot.dof_indices], strict=True):
            name = limit.name
            if abs(value) > limit.velocity_rad_s:
                rejected_state['velocity_violations'].append(dict(
                    joint=name, speed_rad_s=float(value), official_urdf_rad_s=bounds[name]['velocity_rad_s'],
                    exceeds_urdf=bool(abs(value) > bounds[name]['velocity_rad_s'])))
    model = {limit.name: dict(position_rad=limit.position_rad, effort_nm=max(map(abs, limit.torque_nm)),
                              velocity_rad_s=limit.velocity_rad_s)
             for limit in env.robot.limits}
    return (dict(platforms=platforms, outcome=outcome, weight_sha256=digest, checked_frames=len(position),
                 exceeding_frames=result['exceeding_frames'], rejected_state=rejected_state, joints=per_joint), model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urdf', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    limits = load_reference(args.urdf)
    actors = [
        ('baseline', BASELINE, BASELINE_HASH),
        ('video_timing', JUMP_REPORT/'search/video_timing.npy',
         '67062537ce6f6a0d54448a620bd83ffb6dbddfe0d98fd8496e0cf14e7b30df87'),
        ('retimed', JUMP_REPORT/'search/retimed.npy',
         'd48a19aa7b9a4b632993c10e1e9ed10010dc6da282491c09c6789aeb669b4132'),
        ('short_jump_candidate', JUMP_REPORT/'local/actor.npy',
         '8ea6b480c8ce0bee909d7c456f99a44bc471dc528f921258b375e5cd1fe7c398'),
    ]
    trials = {}
    for case, weights, digest in actors:
        trials[case], model = replay(weights, digest, limits, platforms=True)
    write_json(args.output, dict(
        source=f'https://github.com/unitreerobotics/unitree_ros/blob/{URDF_COMMIT}/{URDF_FILE}',
        urdf_sha256=URDF_SHA256,
        local_guardian_target_slew_rad_s=MAX_TARGET_SPEED, seed=TRAINING_SEED,
        urdf_joints=limits, local_model_joints=model, trials=trials))


if __name__ == '__main__':
    main()
