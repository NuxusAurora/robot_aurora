"""Render archived jump trials through the native NeuroBot workbench and its camera."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from apps.workbench.camera import Camera, HEIGHT, WIDTH
from apps.workbench.desktop import SUPPORT, Workbench, create_root, show_sections
from simulation.jump import JumpActor, trial
from core.evaluator.jump import verdict


AUDIT = ROOT / "artifacts/reports/jump-resume-20261205T1128Z"
EARLY = (ROOT / "artifacts/reports/workbench/jump-recording-20261205T110646Z/experiment/missions"
         / "a367232bf8c34d75a447d3ed47860ef5/round-1")
FPS = 30
TICKS_PER_SECOND = 500
WINDOW = (1600, 900)


@dataclass(frozen=True)
class Stage:
    name: str
    actor: Path
    decision: Path
    seed: int
    note: str
    # Endpoints are verified physical steps. The third column is the slow-motion divisor.
    spans: tuple[tuple[int, int, int], ...]
    original: Path | None = None

    def sources(self):
        decision = json.loads(self.decision.read_bytes())
        if self.original:
            original = json.loads(self.original.read_bytes())
            if original["model"] != decision["model"] or original["outcome"] != "passed":
                raise ValueError("original mission and independent qualification disagree")
            row = original["measurements"]
        else:
            row = next(r for r in decision["trials"] if r["seed"] == self.seed)
        if row["seed"] != self.seed:
            raise ValueError("wrong replay seed")
        return decision, row


STAGES = (
    Stage("早期尝试", EARLY / "work-098267139fbf47dda67cb98b44032e79/actor.npy",
          EARLY / "evaluations/decision.json", 4359, "机器人屈膝试跳，随后向后倒下。双脚未能同时腾空。",
          ((270, 1324, 2),)),
    Stage("续训第一版", AUDIT / "candidate-1/actor.npy", AUDIT / "candidate-1/evaluations/decision.json",
          4359, "下蹲后蹬地，双脚短暂离开地面。落地时左踝速度触发保护。",
          ((330, 675, 4), (675, 750, 12), (750, 799, 4))),
    Stage("续训第二版", AUDIT / "candidate-2/actor.npy", AUDIT / "candidate-2/evaluations/decision.json",
          9653, "双脚越过 5 毫米门槛。这个初态落地后连续站稳 1.964 秒，距离要求还差 36 毫秒。",
          ((340, 688, 4), (688, 807, 8), (807, 1038, 2), (1038, 1305, 1))),
    Stage("续训第三版", AUDIT / "candidate-3/actor.npy", AUDIT / "candidate-3/evaluations/decision.json",
          73109, "在原任务初态重试。双脚腾空、落地屈膝缓冲，随后在原地站稳。",
          ((260, 650, 2), (650, 728, 4), (728, 786, 15), (786, 990, 3),
           (990, 1250, 1), (1250, 2250, 1)), AUDIT / "original-replay.json")
)


def verify_row(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("unexpected jump measurements")
    for key, value in expected.items():
        matches = (math.isclose(actual[key], value, abs_tol=1e-11, rel_tol=1e-11)
                   if isinstance(value, float) else actual[key] == value)
        if not matches:
            raise ValueError(f"replay differs at {key}: {actual[key]} vs {value}")


def timeline(spans):
    """Return one increasing physics step per video frame, including the last verified pose."""
    result = {}
    previous_end = None
    for start, end, divisor in spans:
        if end <= start or divisor < 1 or previous_end not in (None, start):
            raise ValueError("invalid shot boundaries")
        count = round((end - start) * FPS * divisor / TICKS_PER_SECOND)
        if not 1 <= count <= end - start:
            raise ValueError("each video frame needs a distinct physics step")
        for i in range(count):
            result[start + round(i * (end - start) / count)] = divisor
        previous_end = end
    result[end] = divisor
    return result


def unpack_window(dump):
    header = struct.unpack_from(">25I", dump)
    w, h = WINDOW
    if (header[1:8] != (7, 2, 24, w, h, 0, 0) or header[11:13] != (32, w * 4)
            or header[14:17] != (0xff0000, 0xff00, 0xff)):
        raise ValueError("expected a 24-bit little-endian X11 workbench")
    pixels = memoryview(dump)[header[0] + 12 * header[19]:]
    if len(pixels) != w * h * 4:
        raise ValueError("incomplete window capture")
    return pixels


def check_window(app, pixels, frame):
    """Verify all operator panels and match the center of the captured window to the camera."""
    root = app.root
    w, h = WINDOW
    if app.fullscreen or (root.winfo_width(), root.winfo_height()) != WINDOW:
        raise ValueError("the complete workbench is required")
    for panel in (app.route, app.brain, app.evolver, app.camera_panel, app.lower):
        x = panel.winfo_rootx() - root.winfo_rootx()
        y = panel.winfo_rooty() - root.winfo_rooty()
        if (not panel.winfo_ismapped() or x < 0 or y < 0 or
                x + panel.winfo_width() > w or y + panel.winfo_height() > h):
            raise ValueError("workbench panel is missing or clipped")
    x, y, x2, y2 = app.canvas.bbox(app.image_item)
    dw, dh = x2 - x, y2 - y
    x += app.canvas.winfo_rootx() - root.winfo_rootx()
    y += app.canvas.winfo_rooty() - root.winfo_rooty()
    # Avoid widgets over the image perimeter. The lattice includes the head, limbs, and floor.
    xs = np.arange(dw // 8, dw * 7 // 8, 4)
    ys = np.arange(dh // 7, dh * 13 // 14, 4)
    window = np.frombuffer(pixels, np.uint8).reshape(h, w, 4)
    actual = window[y + ys[:, None], x + xs, 2::-1]
    original = np.frombuffer(frame["rgb"], np.uint8).reshape(HEIGHT, WIDTH, 3)
    expected = original[(ys * HEIGHT // dh)[:, None], xs * WIDTH // dw]
    if not np.array_equal(actual, expected):
        raise ValueError(f"camera/window mismatch in {np.mean(np.any(actual != expected, axis=2)):.1%} of samples")
    return [x, y, dw, dh]


class PlaybackSession:
    """The desktop reads this session like a live feed, with frames supplied by the physics clock."""
    frame = None

    def snapshot(self):
        return None, self.frame, None, None


def prepare_desktop(work):
    root = create_root()
    app = Workbench(root, work / "archive-view", [])
    root.geometry(f"{WINDOW[0]}x{WINDOW[1]}+0+0")
    root.resizable(False, False)
    root.update()
    app.input.insert("1.0", json.loads((AUDIT / "mission/request.json").read_bytes())["instruction"])
    app.input.configure(state="disabled", insertontime=0)
    app.send.configure(state="disabled")
    app.history.configure(values=tuple(s.name for s in STAGES))
    app.session = PlaybackSession()
    return app


def write_stage(app, stage, stream):
    decision, reference = stage.sources()
    actor = JumpActor.load(stage.actor, decision["model"])
    selected = timeline(stage.spans)
    passed = sum(not verdict(row) for row in decision["trials"])
    app.history.current(STAGES.index(stage))
    app.status.set(f"训练回放 · {stage.name}")
    show_sections(app.brain_text, [
        ("任务目标", "在标准平地原地跳一次，落地后站稳。"),
        ("动作观察", stage.note),
        ("验收条件", "双脚离地至少 20 毫秒，峰值间隙至少 5 毫米。最大水平偏移不超过 5 厘米，落地后不补步，连续站稳 2 秒。")
    ])
    archived = (f"连续腾空　{2 * reference['flight_ticks']} 毫秒\n"
                f"峰值间隙　{reference['clearance_m'] * 1000:.2f} 毫米\n"
                f"水平偏移　{reference['drift_m'] * 100:.2f} 厘米")
    if reference["steps"] == 2250:
        archived += f"\n连续站稳　{reference['quiet_ticks'] / TICKS_PER_SECOND:.3f} 秒"
    result = f"{passed} / {len(decision['trials'])} 个预留初态通过。"
    if stage.original:
        result += "\n原指令重试通过，落地后无补步。"
    current_camera = None
    feet = None
    standing_height = 0.0
    quiet_ticks = 0
    rendered = []
    camera_rects = set()
    camera_hashes = set()

    def observe_tick(step):
        nonlocal quiet_ticks
        env = current_camera.env
        state = env.last_verified_sample.state
        if env.last_verified_sample.step != step or env.steps != step:
            raise ValueError("workbench and physics clocks diverged")
        supported = state.foot_contact.left and state.foot_contact.right
        if step > 1250:
            stable = (supported and state.base_height >= standing_height - .04
                      and np.linalg.norm(state.linear_velocity) < .05
                      and np.linalg.norm(state.angular_velocity) < .15 and abs(state.orientation[0]) > .995)
            quiet_ticks = quiet_ticks + 1 if stable else 0
        if step not in selected:
            return False
        frame = current_camera.frame("live")
        if frame["camera_error"] or not frame["rgb"]:
            raise RuntimeError(f"missing workbench camera at step {step}: {frame['camera_error']}")
        clearance = max(0., float(np.min(env.data.geom_xpos[feet, 2] - env.model.geom_size[feet, 0])))
        support = SUPPORT[state.foot_contact.left, state.foot_contact.right]
        action = f"{support}\n最低足底间隙　{1000 * clearance:.2f} 毫米"
        if step > 1250:
            action += f"\n固定停止后连续站稳　{quiet_ticks / TICKS_PER_SECOND:.3f} 秒"
        show_sections(app.proposals, [("本帧测量", action), ("本次试验记录", archived), ("独立验收", result)])
        app.session.frame = frame
        app.set_frame(frame)
        speed = "原速" if selected[step] == 1 else f"1/{selected[step]} 速"
        app.caption.set(f"G1 · MuJoCo　{stage.name}回放　·　{speed}　·　仿真 {frame['seconds']:.3f} 秒")
        app.root.update()
        capture = subprocess.check_output(["xwd", "-silent", "-id", str(app.root.winfo_id())], timeout=8)
        pixels = unpack_window(capture)
        camera_rects.add(tuple(check_window(app, pixels, frame)))
        camera_hashes.add(hashlib.sha256(frame["rgb"]).digest())
        stream.write(pixels)
        rendered.append(step)
        return False

    @contextmanager
    def workbench_view(env):
        nonlocal current_camera, feet, standing_height
        current_camera = Camera(env)
        feet = np.asarray(list(env.robot.foot_geoms))
        standing_height = env.last_verified_sample.state.base_height
        try:
            # Camera.sync normally throttles to wall time. The film samples real physics steps.
            yield SimpleNamespace(is_running=current_camera.is_running, on_inference=current_camera.on_inference,
                                  sync=lambda: None)
            if env.steps == env.last_verified_sample.step:
                observe_tick(env.steps)
        finally:
            current_camera.close()

    actual = trial(actor, stage.seed, viewer=workbench_view, requests=observe_tick)
    verify_row(actual, reference)
    if rendered != list(selected) or quiet_ticks != actual["quiet_ticks"]:
        raise ValueError("incomplete frame sequence or mismatched stability measurement")
    if len(camera_hashes) != len(selected):
        raise ValueError("duplicate camera image in the replay")
    return dict(stage=stage.name, actor=str(stage.actor.relative_to(ROOT)), model=decision["model"],
                decision=str(stage.decision.relative_to(ROOT)), original=str(stage.original.relative_to(ROOT))
                if stage.original else None, replay=actual, independent_cases_passed=passed,
                spans=[list(s) for s in stage.spans], frames=len(rendered), unique_camera_images=len(camera_hashes),
                camera_rectangles=[list(r) for r in sorted(camera_rects)])


def make_chapters(path):
    lines = [";FFMETADATA1", "title=G1 原地跳跃训练 · 工作台回放"]
    frame_count = 0
    for stage in STAGES:
        end = frame_count + len(timeline(stage.spans))
        lines.extend(["[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={frame_count}", f"END={end}", f"title={stage.name}"])
        frame_count = end
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="a new or empty output directory")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    movie = dest / "G1-跳跃训练-工作台回放.mp4"
    manifest = dest / "replay.json"
    if movie.exists() or manifest.exists():
        parser.error("choose a destination without an existing film or replay manifest")
    with tempfile.TemporaryDirectory(dir=dest, prefix=".render-") as directory:
        work = Path(directory)
        chapters = work / "chapters.ffmeta"
        make_chapters(chapters)
        app = prepare_desktop(work)
        try:
            command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                       "-pix_fmt", "bgr0", "-s", f"{WINDOW[0]}x{WINDOW[1]}", "-r", str(FPS), "-i", "pipe:0",
                       "-f", "ffmetadata", "-i", str(chapters), "-map", "0:v", "-map_metadata", "1",
                       "-map_chapters", "1", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-threads", "4",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(work / movie.name)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                stages = []
                for stage in STAGES:
                    stages.append(write_stage(app, stage, encoder.stdin))
                    print(f"{stage.name}  {stages[-1]['frames']} frames", flush=True)
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("video encoding failed")
        finally:
            app.root.destroy()
        video_sha = hashlib.sha256((work / movie.name).read_bytes()).hexdigest()
        data = dict(file=movie.name, sha256=video_sha, size=list(WINDOW), fps=FPS, physics_hz=TICKS_PER_SECOND,
                    capture="apps.workbench.desktop.Workbench / apps.workbench.camera.Camera / X11 window",
                    stages=stages)
        (work / manifest.name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (work / movie.name).rename(movie)
        (work / manifest.name).rename(manifest)


if __name__ == "__main__":
    main()
