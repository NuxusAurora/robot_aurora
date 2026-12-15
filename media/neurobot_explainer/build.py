"""Render the silent NeuroBot film, the recording script and matching optional subtitles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from edit import FPS, HERE, make_edit, manuscript, read_story, subtitles
from film import CLIP, ROOT, SIZE, Evidence, font, frame_image


TITLE = "NeuroBot｜一句话，十个脚印"
VIDEO = "NeuroBot-无声画面.mp4"
SCRIPT = "NeuroBot-配音稿.txt"
SRT = "NeuroBot-中文字幕.srt"


def prepare(work, project_python):
    work.mkdir(parents=True, exist_ok=True)
    model = work / "model"
    stamp = model / "source.json"
    sources = [
        HERE / "model_views.py",
        *sorted((ROOT / "assets/robots/unitree_g1").rglob("*.STL")),
        ROOT / "assets/robots/unitree_g1/g1.xml",
    ]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if not (
        stamp.is_file()
        and json.loads(stamp.read_text()) == hashes
        and all((model / f"g1-{i:03}.png").is_file() for i in range(121))
    ):
        subprocess.run([project_python, HERE / "model_views.py", model], check=True)
        stamp.write_text(json.dumps(hashes, sort_keys=True))
    source = json.loads((CLIP.parent / "run.json").read_text())
    digest = hashlib.sha256(CLIP.read_bytes()).hexdigest()
    if digest != source["mp4_sha256"]:
        raise ValueError("single-step footage does not match the archived trial")
    frames = work / "clip"
    frames.mkdir(exist_ok=True)
    stamp = frames / "source.sha256"
    if not (
        stamp.is_file()
        and stamp.read_text() == digest
        and all((frames / f"{i:03}.jpg").is_file() for i in range(source["frames"]))
    ):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                CLIP,
                "-map",
                "0:v:0",
                "-fps_mode",
                "passthrough",
                "-threads",
                "2",
                "-q:v",
                "2",
                "-start_number",
                "0",
                frames / "%03d.jpg",
            ],
            check=True,
        )
        stamp.write_text(digest)


def encode_scene(job):
    scene, edit, work = job
    evidence = Evidence()
    path = work / (scene["id"] + ".mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{SIZE[0]}x{SIZE[1]}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        "2",
        "-filter_threads",
        "1",
        path,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for f in range(scene["frames"]):
            im = frame_image(scene, f, edit, work, evidence)
            process.stdin.write(im.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"could not encode {scene['id']}")
    print(f"{scene['id']}: {scene['frames']} frames", flush=True)
    return path


def proof(edit, work):
    evidence = Evidence()
    contact = Image.new("RGB", (1350, 3 * 280), "#e7e9dd")
    d = ImageDraw.Draw(contact)
    for i, scene in enumerate(edit["scenes"]):
        sec = scene["beats"][-1] + 1 if scene["id"] != "footfall" else 7.0
        im = frame_image(scene, round(sec * FPS), edit, work, evidence)
        im.thumbnail((450, 253), Image.Resampling.LANCZOS)
        x, y = (i % 3) * 450, (i // 3) * 280
        contact.paste(im, (x, y))
        d.text((x + 10, y + 255), scene["title"], font=font("sans", 10), fill="#20302d")
    contact.save(work / "proof.jpg", quality=91)


def publish(work, output, story, edit, files):
    output.mkdir(parents=True, exist_ok=True)
    # The concat list only uses our fixed scene names, relative to the manifest.
    listing = work / "scenes.ffconcat"
    listing.write_text("ffconcat version 1.0\n" + "".join(f"file '{f.name}'\n" for f in files))
    chapters = [";FFMETADATA1", "title=" + TITLE, "comment=无音轨，供自行配音。"]
    for scene in edit["scenes"]:
        chapters.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={scene['frame']}",
                f"END={scene['frame'] + scene['frames']}",
                "title=" + scene["title"],
            ]
        )
    metadata = work / "chapters.ffmeta"
    metadata.write_text("\n".join(chapters) + "\n", encoding="utf-8")
    with TemporaryDirectory(dir=output) as staging:
        staging = Path(staging)
        (staging / SRT).write_text(subtitles(edit), encoding="utf-8")
        (staging / SCRIPT).write_text(manuscript(story, edit), encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "concat",
                "-i",
                listing,
                "-i",
                metadata,
                "-map",
                "0:v:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-an",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                staging / VIDEO,
            ],
            check=True,
        )
        for name in (SRT, SCRIPT, VIDEO):
            (staging / name).replace(output / name)


def build(work, output, project_python, jobs, proof_only=False):
    story = read_story()
    edit = make_edit(story)
    prepare(work, project_python)
    proof(edit, work)
    if proof_only:
        return
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        files = list(pool.map(encode_scene, [(s, edit, work) for s in edit["scenes"]]))
    publish(work, output, story, edit, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--cache", type=Path, help="keep intermediate pictures outside the project")
    parser.add_argument("--project-python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--proof-only", action="store_true", help="write a contact sheet in --cache")
    args = parser.parse_args()
    if args.proof_only and not args.cache:
        parser.error("--proof-only needs --cache")
    if args.cache:
        build(
            args.cache.resolve(), args.output.resolve(), args.project_python, args.jobs, args.proof_only
        )
    else:
        with TemporaryDirectory(prefix="neurobot-film-") as directory:
            build(Path(directory), args.output.resolve(), args.project_python, args.jobs)
