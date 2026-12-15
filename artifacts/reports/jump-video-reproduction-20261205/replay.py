"""Render a side view of two protected simulations at their original speed."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from fit import BASELINE, BASELINE_HASH, TRAINING_SEED
from measure import END, TRACE_COLUMNS, JumpActor, measure

WIDTH, HEIGHT = 640, 400


def render(actor, output, *, platforms):
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 90., -7., 3.8
    camera.lookat[:] = (.69, 0., .64)
    renderer = None
    pixels = None
    frames = 0
    command = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', '50', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        def observe(env):
            nonlocal renderer, pixels, frames
            if env.steps % 10 or env.steps >= END:
                return
            if renderer is None:
                renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
            renderer.update_scene(env.data, camera=camera)
            pixels = np.ascontiguousarray(renderer.render()).tobytes()
            encoder.stdin.write(pixels)
            frames += 1

        try:
            outcome, trace = measure(actor, TRAINING_SEED, platforms=platforms, observer=observe, trace=True)
            for _ in range(END // 10 - frames):
                encoder.stdin.write(pixels)
        finally:
            encoder.stdin.close()
            if renderer is not None:
                renderer.close()
        if encoder.wait():
            raise RuntimeError('ffmpeg failed to encode the simulation')
    return outcome, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    candidate = JumpActor.load(args.weights, args.sha256)
    reference = JumpActor.load(BASELINE, BASELINE_HASH)
    with TemporaryDirectory() as temp:
        reference_file, candidate_file = (Path(temp)/filename for filename in ('baseline.mp4', 'candidate.mp4'))
        baseline, baseline_trace = render(reference, reference_file, platforms=True)
        outcome, trace = render(candidate, candidate_file, platforms=True)
        trace_path = args.output.with_suffix('.npz')
        if trace_path.exists():
            parser.error('trace output already exists')
        np.savez_compressed(trace_path, columns=TRACE_COLUMNS, baseline=baseline_trace, candidate=trace)
        font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        parts = []
        for i, (label, row) in enumerate([('原地小跳权重', baseline), ('按视频动作训练的候选', outcome)]):
            heading = f"drawtext=fontfile={font}:text={label}:x=14:y=12:fontsize=23:fontcolor=white"
            footnote = '双脚首次触地前移未测得'
            if row['feet_forward_at_touch_m'] is not None:
                feet_cm = 100 * min(row['feet_forward_at_touch_m'])
                footnote = f'双脚首次触地较短侧 {feet_cm:.1f} cm'
            if row['trip_reason']:
                footnote += f" · {row['verified_steps']*.002:.2f} 秒触发保护，画面定格"
            subtitle = (f"drawtext=fontfile={font}:text={footnote}:x=14:y=h-th-12:"
                        "fontsize=17:fontcolor=white:box=1:boxcolor=black@0.65")
            parts.append(f'[{i}:v]{heading},{subtitle}[p{i}]')
        steps = ';'.join(parts + ['[p0][p1]hstack=inputs=2'])
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(reference_file),
                        '-i', str(candidate_file), '-filter_complex', steps, '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)], check=True)


if __name__ == '__main__':
    main()
