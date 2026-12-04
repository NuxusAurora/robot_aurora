from core.interfaces.robot_state import FootContact, RobotState


def joint_state(position=(0.0,), velocity=(0.0,)):
    return RobotState(timestamp=0.0, orientation=(1., 0., 0., 0.), angular_velocity=(0., 0., 0.),
                      linear_velocity=(0., 0., 0.), joint_position=position, joint_velocity=velocity,
                      foot_contact=FootContact(left=True, right=True), base_height=.79,
                      terrain_normal=(0., 0., 1.), episode_id="unit-test")


def stand(sequence_id, timeout_steps):
    return {"action": "stand", "parameters": {"timeout_steps": timeout_steps}, "sequence_id": sequence_id}


def stop(sequence_id, emergency=False):
    return {"action": "emergency_stop" if emergency else "stop", "parameters": {}, "sequence_id": sequence_id}
