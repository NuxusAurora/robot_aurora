"""Read-only offscreen viewer for the environment owned by the mission runtime."""
from contextlib import contextmanager, nullcontext
import logging

import mujoco


WIDTH, HEIGHT = 640, 480
FRAME_INTERVAL = 1 / 30


class Camera:
    def __init__(self, env, publish=None):
        self.env = env
        self.publish = publish
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0., 0., .70)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.55, 135., -12.
        self.renderer = self.camera_error = None
        try:
            self.renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
        except Exception as error:
            self.camera_error = str(error) or type(error).__name__
        self.next_frame = 0.
        self.last_policy = None
        self.inference_count = 0

    def on_inference(self, skill):
        self.last_policy = skill
        self.inference_count += 1

    def lock(self):
        # Both the camera and MjData belong to the physics thread.
        return nullcontext()

    def is_running(self):
        return True  # Operator interrupts use the runtime's signal_requests handler.

    def sync(self):
        seconds = self.env.last_verified_sample.state.timestamp
        if seconds >= self.next_frame:
            self.publish(self.frame('live'))
            self.next_frame = seconds + FRAME_INTERVAL

    def frame(self, phase):
        env = self.env
        sample = env.last_verified_sample
        rgb = None
        if self.renderer is not None and self.camera_error is None:
            try:
                self.renderer.update_scene(env.data, camera=self.cam)
                rgb = self.renderer.render().tobytes()
            except Exception as error:
                # A graphics failure is a display issue, never grounds for motor training.
                self.camera_error = str(error) or type(error).__name__
        return dict(phase=phase, episode=sample.state.episode_id, step=sample.step,
                    seconds=sample.state.timestamp, height=sample.state.base_height,
                    feet=sample.state.foot_contact.model_dump(), control=env.control_status(),
                    last_policy=self.last_policy, inferences=self.inference_count,
                    rgb=rgb, camera_error=self.camera_error)

    def close(self):
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception as error:
                logging.getLogger(__name__).warning('Camera cleanup failed: %s', error)


@contextmanager
def camera_viewer(env, publish):
    camera = Camera(env, publish)
    try:
        yield camera
    finally:
        try:
            publish(camera.frame('last'))
        finally:
            camera.close()


def initial_frame():
    from simulation.mujoco_env import MujocoEnv
    camera = Camera(MujocoEnv('workbench-initial'))
    try:
        return camera.frame('initial')
    finally:
        camera.close()
