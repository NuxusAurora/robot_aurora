"""Record synchronized, original-speed MuJoCo views of the frozen NB-12 and NB-13 gaits."""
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
from core.evaluator.brisk_gait import assess_pair, policy
from core.evaluator.pelvis import PelvisTrace
from core.locomotion.brisk_gait import BriskGaitActor
from core.locomotion.level_gait import LevelGaitActor
from core.memory.missions import write_json
from core.memory.registry import sha256
from scripts.evaluate_brisk_gait import BASELINE
from scripts.evaluate_level_gait import snapshot
from simulation.level_gait import run_level_gait
from simulation.motion_env import MotionEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path, help='new directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    case = next(c for c in policy()['primary'] if c['angles'] == [0., 0.] and c['first_foot'] == 'right')
    torch.set_num_threads(1)
    poses, rows, traces = {}, {}, {}
    for name, path, actor in (('baseline', BASELINE, LevelGaitActor), ('candidate', args.candidate, BriskGaitActor)):
        weights, digest = snapshot(path)
        trace = PelvisTrace()
        poses[name] = []

        def record(env):
            trace.observe(env)
            if env.steps % 20 == 0:
                poses[name].append(env.data.qpos.copy())

        row = run_level_gait(actor.load(BytesIO(weights)), 10, case['first_foot'], angles=case['angles'], on_tick=record)
        rows[name] = row | case | dict(model_sha256=digest)
        traces[name] = trace.array()
    result = assess_pair(rows, traces, case, rows['candidate']['model_sha256'])
    if not result['passed']:
        raise ValueError(f"unqualified comparison replay: {result['reasons']}")
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    filters = ['pad=960:568:0:44:color=0x162128', 'drawbox=x=479:y=44:w=2:h=480:color=0x162128:t=fill']

    def label(x, y, size, text, extra=''):
        filters.append(f"drawtext=fontfile={font}:text='{text}':x={x}:y={y}:fontsize={size}:fontcolor=white{extra}")

    label(14, 8, 21, '原步态   NB-12')
    label(494, 8, 21, '调整后   NB-13')
    for name, x in (('baseline',14), ('candidate',494)):
        m = result['metrics'][name]
        label(x, 536, 16, f"{m['speed_between_landings_m_s']:.3f} m/s     扭转 {m['yaw_range_deg']:.2f}°"
                           f"     左右摆幅 {100*m['lateral_range_m']:.1f} cm")
    label(814, 12, 15, '已停稳 · 定格', f":enable='gte(n,{len(poses['candidate'])})'")
    movie = args.output/'comparison.mp4'
    command = ['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x480',
               '-r','25','-i','pipe:0','-vf',','.join(filters),'-an','-c:v','libx264','-threads','3',
               '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    env = MotionEnv('paired-render')
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance, camera.azimuth, camera.elevation = 2.26, 151., -8.
    total = max(map(len, poses.values()))
    with mujoco.Renderer(env.model, height=480, width=480) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for i in range(total):
                pair = [track[min(i, len(track)-1)] for track in poses.values()]
                camera.lookat[:] = ((pair[0][0]+pair[1][0])/2, 0., .68)
                panels = []
                for pose in pair:
                    env.data.qpos[:] = pose
                    mujoco.mj_forward(env.model, env.data)
                    renderer.update_scene(env.data, camera=camera)
                    panels.append(renderer.render().copy())
                encoder.stdin.write(np.concatenate(panels, axis=1).tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('could not encode comparison')
    with (args.output/'pelvis.npz').open('xb') as stream:
        np.savez_compressed(stream, **traces)
    write_json(args.output/'run.json', dict(fps=25, physics_ticks_per_frame=20, panel_frames={k:len(v) for k,v in poses.items()},
               frames=total, rows=rows, observation=result, movie_sha256=sha256(movie),
               traces_sha256=sha256(args.output/'pelvis.npz')))
    print(movie)


if __name__ == '__main__':
    main()
