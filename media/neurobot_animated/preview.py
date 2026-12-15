"""Render a ten-second NeuroBot motion-graphics sample from the original narration."""

import argparse
from array import array
from dataclasses import dataclass
from math import exp, hypot, pi, sin, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neurobot_explainer"))
from film import SIZE, Sheet, ease, u

FPS = 30
DURATION = 10
TOTAL_STEPS = 10
WALK_START = 2.58
STEP_SECONDS = 0.59
WALK_END = WALK_START + STEP_SECONDS * TOTAL_STEPS
ORIGIN = 190
STRIDE = 87
FLOOR = 513

BG, INK, DIM = "#111D29", "#F5F3EC", "#9BB1BD"
GRID, LINE = "#1B2D3A", "#385363"
MINT, AMBER = "#95E5C3", "#FFC778"
DARK_MINT, ALLOY, EDGE = "#346354", "#BFD0D8", "#253A4B"
VOICE_START, VOICE_END, VOICE_DELAY = 8.31, 12.86, 0.23
VOICE = (
    (0.36, 2.63, "我就是告诉它，“你要往前走十步。”"),
    (2.76, 4.68, "然后我们看一下，它是怎么完成的。"),
)


@dataclass(frozen=True)
class Pose:
    landed: int
    hip_x: float
    bob: float
    feet: tuple[tuple[float, float], tuple[float, float]]
    lean: float


def track_x(step):
    return ORIGIN + STRIDE * step


def gait(t):
    progress = min(TOTAL_STEPS, max(0.0, (t - WALK_START) / STEP_SECONDS))
    landed = sum(t >= WALK_START + step * STEP_SECONDS for step in range(1, TOTAL_STEPS + 1))
    phase = min(1.0, max(0.0, progress - landed))
    lift = sin(pi * phase)
    feet = [(ORIGIN - 10, FLOOR), (ORIGIN + 10, FLOOR)]
    for i in range(landed):
        side = (i + 1) % 2
        feet[side] = (track_x(i + 1), feet[side][1])
    if landed < TOTAL_STEPS:
        side = (landed + 1) % 2
        x, y = feet[side]
        feet[side] = (x + (track_x(landed + 1) - x) * ease(phase), y - 34 * lift)
    hip_x = ORIGIN + STRIDE * (progress - 0.46 * ease(progress))
    moving = ease(progress * 4) * ease((TOTAL_STEPS - progress) * 5)
    bob = 3 * lift * moving
    return Pose(landed, hip_x, bob, tuple(feet), moving * (7 - 4 * lift))


class Canvas(Sheet):
    def __init__(self):
        super().__init__(dark=True)
        self.im.paste(BG, (0, 0, *SIZE))
        self.bg, self.ink, self.sub, self.rule = BG, INK, DIM, LINE

    def rounded(self, box, radius, fill, outline=None, width=1):
        self.d.rounded_rectangle(tuple(map(u, box)), radius=u(radius), fill=fill,
                                 outline=outline, width=u(width))


def knee_for(hip, ankle):
    x, y = hip
    dx, dy = ankle[0] - x, ankle[1] - y
    d = max(1.0, hypot(dx, dy))
    h = sqrt(max(0, 74**2 - (d / 2) ** 2))
    return x + dx / 2 + h * dy / d, y + dy / 2 - h * dx / d


def leg(canvas, hip, foot, near):
    ankle = (foot[0] - 4, foot[1] - 15)
    knee = knee_for(hip, ankle)
    fill = ALLOY if near else "#658496"
    canvas.line((*hip, *knee), EDGE, 29)
    canvas.line((*hip, *knee), fill, 22)
    canvas.line((*knee, *ankle), EDGE, 23)
    canvas.line((*knee, *ankle), fill, 15)
    canvas.dot(*knee, 10, EDGE, fill, 2)
    canvas.dot(*ankle, 6, EDGE, fill, 1.5)
    x, y = foot
    canvas.rounded((x - 17, y - 18, x + 27, y), 6, fill, EDGE, 2)
    canvas.line((x - 9, y - 4, x + 22, y - 4), MINT if near else "#8DB4BD", 2)


def arm(canvas, shoulder, swing, near):
    x, y = shoulder
    elbow = (x - 13 + swing, y + 35)
    wrist = (x + 1 + 1.5 * swing, y + 59)
    fill = "#9FB8C7" if near else "#527182"
    canvas.line((*shoulder, *elbow, *wrist), EDGE, 20)
    canvas.line((*shoulder, *elbow, *wrist), fill, 13)
    canvas.dot(*elbow, 7, EDGE, fill, 2)
    canvas.dot(*wrist, 8, EDGE, fill, 2)


def robot(canvas, pose):
    x, lift = pose.hip_x, pose.bob
    hip_y = FLOOR - 148 - lift
    shoulder_x, shoulder_y = x + pose.lean, hip_y - 79
    swing = (pose.feet[1][0] - pose.feet[0][0]) * 0.19
    canvas.ellipse((x - 70, FLOOR + 2, x + 76, FLOOR + 14), "#0A151D")
    leg(canvas, (x - 7, hip_y - 6), pose.feet[0], False)
    arm(canvas, (shoulder_x + 12, shoulder_y + 4), swing, False)
    leg(canvas, (x + 4, hip_y + 1), pose.feet[1], True)
    canvas.rounded((x - 22, hip_y - 13, x + 21, hip_y + 15), 9, "#708D9D", EDGE, 3)
    canvas.poly([(shoulder_x - 32, shoulder_y - 12), (shoulder_x + 31, shoulder_y - 8),
                 (shoulder_x + 26, shoulder_y + 27), (x + 19, hip_y - 14),
                 (x - 20, hip_y - 14), (shoulder_x - 28, shoulder_y + 19)], ALLOY)
    canvas.line((shoulder_x + 30, shoulder_y - 4, shoulder_x + 25, shoulder_y + 25,
                 x + 19, hip_y - 14, x - 16, hip_y - 14), EDGE, 3)
    canvas.line((shoulder_x + 10, shoulder_y + 28, shoulder_x + 23, shoulder_y + 28), "#3F6F72", 4)
    canvas.rounded((shoulder_x - 5, shoulder_y - 28, shoulder_x + 13, shoulder_y - 10), 4, EDGE)
    canvas.rounded((shoulder_x - 23, shoulder_y - 75, shoulder_x + 36, shoulder_y - 23),
                   14, "#DDE8E9", EDGE, 3)
    canvas.rounded((shoulder_x - 3, shoulder_y - 62, shoulder_x + 36, shoulder_y - 39),
                   7, "#142B37")
    canvas.line((shoulder_x + 14, shoulder_y - 51, shoulder_x + 26, shoulder_y - 51), MINT, 3)
    canvas.dot(shoulder_x - 16, shoulder_y - 50, 5, "#738F9F")
    arm(canvas, (shoulder_x - 21, shoulder_y + 1), -swing, True)
    canvas.dot(shoulder_x - 21, shoulder_y + 1, 9, EDGE, ALLOY, 2)


def background(canvas):
    for x in range(65, 1230, 32):
        for y in range(230, 517, 32):
            canvas.dot(x, y, 1, GRID)
    canvas.line((68, 74, 1212, 74), LINE)
    canvas.text(68, 31, "NeuroBot", 27, INK, "latin")
    canvas.text(1212, 35, "动作示意", 19, DIM, align="right")
    canvas.line((68, FLOOR, 1212, FLOOR), LINE, 2)
    canvas.rounded((68, 535, 1212, 608), 12, "#192D39")
    for y, label in ((555, "左脚"), (587, "右脚")):
        canvas.text(88, y - 10, label, 18, DIM)
        canvas.line((171, y, 1177, y), LINE)


def landmarks(canvas, t, landed):
    for step in range(1, TOTAL_STEPS + 1):
        y = 587 if step % 2 else 555
        x = track_x(step)
        if step <= landed:
            delta = t - (WALK_START + step * STEP_SECONDS)
            if 0 <= delta < 0.38:
                radius = 12 + 16 * ease(delta / 0.38)
                canvas.dot(x, y, radius, outline=DARK_MINT, w=1.7)
            canvas.dot(x, y, 11, MINT)
            canvas.text(x, y - 6, str(step), 12, BG, "mono", "center")
        else:
            canvas.dot(x, y, 4, LINE)
    if landed == TOTAL_STEPS:
        for x in (track_x(9), track_x(10)):
            canvas.line((x - 14, FLOOR + 13, x + 14, FLOOR + 13), MINT, 3)


def frame(t):
    canvas = Canvas()
    pose = gait(t)
    background(canvas)
    landmarks(canvas, t, pose.landed)
    robot(canvas, pose)

    inset = round(18 * (1 - ease(t / 0.55)))
    canvas.text(68 + inset, 107, "往前走十步", 69, INK, "bold")
    if t < WALK_START:
        label, color = "收到指令", AMBER
    elif pose.landed == TOTAL_STEPS:
        label, color = "双脚着地，停稳", MINT
    else:
        label, color = "左右脚交替落地", MINT
    canvas.dot(76, 194, 5, color)
    canvas.text(93, 182, label, 23, color, "bold")

    canvas.text(1208, 102, f"{pose.landed:02d} / 10", 58,
                MINT if pose.landed == TOTAL_STEPS else INK, "mono", "right")
    canvas.text(1208, 175, "已落脚", 21, DIM, align="right")
    for start, end, text in VOICE:
        if start <= t < end:
            canvas.text(640, 646, text, 31, INK, align="center")
            break
    return canvas.im


def make_ticks(path):
    rate = 48000
    samples = array("h", [0]) * (rate * DURATION)
    for n in range(1, TOTAL_STEPS + 1):
        offset = round((WALK_START + n * STEP_SECONDS) * rate)
        for i in range(round(rate * 0.09)):
            t = i / rate
            sound = (sin(2 * pi * 124 * t) + 0.27 * sin(2 * pi * 287 * t))
            samples[offset + i] = round(1600 * sound * exp(-44 * t) * min(1, t * 800))
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())


def render(narration, output):
    with TemporaryDirectory(prefix="neurobot-preview-") as directory:
        ticks = Path(directory) / "ticks.wav"
        make_ticks(ticks)
        audio = (
            f"[1:a]atrim=start={VOICE_START}:end={VOICE_END},asetpts=PTS-STARTPTS,"
            "aformat=channel_layouts=mono,highpass=f=76,lowpass=f=10000,"
            "acompressor=threshold=0.10:ratio=2.4:attack=6:release=92,volume=6dB,"
            f"afade=t=in:d=0.035,afade=t=out:st={VOICE_END - VOICE_START - 0.12:.2f}:d=0.12,"
            f"adelay={round(VOICE_DELAY * 1000)}[voice];"
            "[voice][2:a]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.94[audio]"
        )
        width, height = SIZE
        command = [
            "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
            "-i", str(narration), "-i", str(ticks), "-filter_complex", audio,
            "-map", "0:v:0", "-map", "[audio]", "-t", str(DURATION),
            "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "3",
            "-filter_threads", "1", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-c:a", "aac", "-b:a", "144k", "-ar", "48000",
            "-movflags", "+faststart", "-metadata", "title=NeuroBot 10 秒动画样片",
            str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index in range(DURATION * FPS):
                encoder.stdin.write(frame(index / FPS).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the animated sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("narration", type=Path, help="the 01:55 original recording")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.narration, args.output)
