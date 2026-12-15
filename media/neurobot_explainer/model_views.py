"""Photograph the repository's G1 stand keyframe on a transparent studio background."""

import argparse
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/robots/unitree_g1/g1.xml"
VIEWS = 121
WIDTH, HEIGHT = 680, 1000


def photograph(destination, count=VIEWS):
    destination.mkdir(parents=True, exist_ok=True)
    spec = mujoco.MjSpec.from_file(str(SOURCE))
    # These lights exist only in the renderer's copy of the stand keyframe.
    for direction, diffuse, specular in [
        ((-0.6, 0.5, -0.85), (0.81, 0.77, 0.67), (0.58, 0.55, 0.48)),
        ((0.3, -0.8, -0.4), (0.36, 0.49, 0.56), (0.20, 0.25, 0.28)),
    ]:
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            dir=direction,
            diffuse=diffuse,
            specular=specular,
            castshadow=False,
        )
    model = spec.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.headlight.ambient[:] = (0.25, 0.26, 0.26)
    model.vis.headlight.diffuse[:] = (0.52, 0.55, 0.56)
    model.vis.headlight.specular[:] = (0.28, 0.29, 0.3)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0, 0, 0.64)
    camera.elevation, camera.distance = -5, 1.95
    visible = mujoco.MjvOption()
    visible.geomgroup[:] = (0, 0, 1, 0, 0, 0)
    visible.sitegroup[:] = 0
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-i",
        "pipe:0",
        "-threads",
        "2",
        "-start_number",
        "0",
        str(destination / "g1-%03d.png"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for angle in np.linspace(143, 207, count):
                camera.azimuth = angle
                renderer.disable_segmentation_rendering()
                renderer.update_scene(data, camera=camera, scene_option=visible)
                rgb = renderer.render().copy()
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data, camera=camera, scene_option=visible)
                mask = renderer.render()[:, :, 0] >= 0
                rgba = np.dstack((rgb, mask.astype(np.uint8) * 255))
                encoder.stdin.write(rgba.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("could not encode the G1 views")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=VIEWS)
    args = parser.parse_args()
    photograph(args.destination, args.count)
