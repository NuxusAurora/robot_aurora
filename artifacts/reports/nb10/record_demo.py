"""Record full-body and foot views of the same standard-flat neural episode at real-time speed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core.evaluator.single_step import SingleStepMeasurements
from core.memory.registry import sha256
from scripts.evaluate_single_step import frozen_actor
from simulation.motion_env import MotionEnv
from simulation.single_step import run_single_step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actor', type=Path)
    p.add_argument('output', type=Path, help='new recording directory')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    digest = sha256(args.actor)
    torch.set_num_threads(1)
    actor = frozen_actor(args.actor, digest)
    env = MotionEnv('nb10-recording')
    m = SingleStepMeasurements(env)
    cameras = []
    for height, distance, azimuth in [(.62, 2.35, 124.), (.185, .88, 97.)]:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = (.04, 0., height)
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -9.
        cameras.append(cam)
    path = args.output/'single-step.mp4'
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', '960x480', '-r', '25', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '19',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    frames = 0
    with mujoco.Renderer(env.model, height=480, width=480) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
        def record(env):
            nonlocal frames
            m.observe(env)
            if env.steps % 20:
                return
            views = []
            for cam in cameras:
                renderer.update_scene(env.data, camera=cam)
                views.append(renderer.render().copy())
            ffmpeg.stdin.write(np.concatenate(views, axis=1).tobytes())
            frames += 1
        try:
            run_single_step(env, actor, record, m.start, m.capture)
        finally:
            ffmpeg.stdin.close()
        if ffmpeg.wait() != 0:
            raise RuntimeError('ffmpeg could not encode the recording')
    result = dict(actor_sha256=digest, mp4_sha256=sha256(path), fps=25, frames=frames, **m.result(env))
    (args.output/'run.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(path, result['passed'], frames)
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
