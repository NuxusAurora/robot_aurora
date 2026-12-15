"""Record a native-speed full-body and foot view from one frozen neural replay."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.evaluator.level_gait import assess
from core.locomotion.level_gait import LevelGaitActor
from core.memory.missions import write_json
from core.memory.registry import sha256
from scripts.evaluate_level_gait import snapshot
from simulation.level_gait import run_level_gait
from simulation.motion_env import MotionEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--first', choices=('left','right'), default='right')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    weights, digest = snapshot(args.candidate)
    torch.set_num_threads(1)
    poses = []

    def record(env):
        if env.steps % 20 == 0:  # 500 Hz physics sampled at 25 frames per simulated second
            poses.append(env.data.qpos.copy())

    row = run_level_gait(LevelGaitActor.load(BytesIO(weights)), 10, args.first, on_tick=record)
    metrics, reasons = assess(row)
    if reasons:
        raise ValueError(f'recording replay failed: {reasons}')
    env = MotionEnv('level-gait-render')
    cameras = []
    for center, distance, azimuth in [((.72,0.,.70), 2.78, 103.), ((0.,0.,.22), 1.13, 98.)]:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = center
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -9.
        cameras.append(cam)
    movie = args.output/'ten-steps.mp4'
    cmd = ['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x480',
           '-r','25','-i','pipe:0','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(movie)]
    with mujoco.Renderer(env.model, height=480, width=480) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        try:
            for pose in poses:
                env.data.qpos[:] = pose
                mujoco.mj_forward(env.model,env.data)
                cameras[1].lookat[0] = pose[0]
                views = []
                for camera in cameras:
                    renderer.update_scene(env.data,camera=camera)
                    views.append(renderer.render().copy())
                encoder.stdin.write(np.concatenate(views,axis=1).tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('failed to encode MuJoCo replay')
    write_json(args.output/'run.json', dict(model_sha256=digest, movie_sha256=sha256(movie), fps=25,
               frames=len(poses), metrics=metrics, row=row))
    print(movie)


if __name__ == '__main__':
    main()
