"""Draw the nine chapters from the G1 model, archived video and measured trials."""

from bisect import bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from edit import FPS


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "artifacts/reports"
CLIP = REPORTS / "nb10/demo-r4/single-step.mp4"
S = 1.5
SIZE = (1920, 1080)
PAPER, INK, SUB, RULE = "#F3F0E7", "#1D302E", "#4C655D", "#C6CABB"
NIGHT, WHITE, DIM, DARKRULE = "#182D2D", "#F4F1E6", "#B7CBC2", "#435C54"
TEAL, MINT, ORANGE, SUN = "#187060", "#C4E89D", "#AA472D", "#F1A36E"
FONTS = {
    "sans": ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    "bold": ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    "serif": ("/usr/share/fonts/opentype/noto/NotoSerifCJK-SemiBold.ttc", 2),
    "latin": ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    "mono": ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
}


def u(value):
    return round(value * S)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=90)
def font(face, size):
    path, index = FONTS[face]
    return ImageFont.truetype(path, u(size), index=index)


@lru_cache(maxsize=900)
def glyphs(words, size, face):
    f = font(face, size)
    left, top, right, bottom = f.getbbox(words, anchor="lt")
    mask = Image.new("L", (max(1, right - left + 2), max(1, bottom - top + 2)))
    ImageDraw.Draw(mask).text((1 - left, 1 - top), words, 255, font=f, anchor="lt")
    return mask


class Sheet:
    def __init__(self, dark=False):
        self.bg, self.ink, self.sub, self.rule = (
            (NIGHT, WHITE, DIM, DARKRULE) if dark else (PAPER, INK, SUB, RULE)
        )
        self.accent = MINT if dark else TEAL
        self.im = Image.new("RGB", SIZE, self.bg)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, words, size, color=None, face="sans", align="left"):
        mask = glyphs(str(words), size, face)
        left = u(x) - round(mask.width * {"left": 0, "center": 0.5, "right": 1}[align])
        self.im.paste(color or self.ink, (left, u(y), left + mask.width, u(y) + mask.height), mask)

    def line(self, coords, color=None, w=1):
        self.d.line([u(v) for v in coords], fill=color or self.rule, width=max(1, u(w)), joint="curve")

    def rect(self, box, color):
        self.d.rectangle(tuple(map(u, box)), fill=color)

    def ellipse(self, box, fill=None, outline=None, w=1):
        self.d.ellipse(tuple(map(u, box)), fill=fill, outline=outline, width=max(1, u(w)))

    def dot(self, x, y, radius, fill=None, outline=None, w=1):
        self.ellipse((x - radius, y - radius, x + radius, y + radius), fill, outline, w)

    def poly(self, points, color):
        self.d.polygon([(u(x), u(y)) for x, y in points], fill=color)

    def arrow(self, x1, y1, x2, y2, color, w=2, head=8):
        self.line((x1, y1, x2, y2), color, w)
        angle = math.atan2(y2 - y1, x2 - x1)
        wings = [
            (x2 - head * math.cos(angle + a), y2 - head * math.sin(angle + a)) for a in (-0.55, 0.55)
        ]
        self.poly([(x2, y2), *wings], color)

    def header(self, source):
        self.text(60, 29, "NeuroBot", 23, face="latin")
        self.line((194, 29, 194, 53), self.rule)
        self.text(211, 32, "人形机器人运动实验", 18, self.sub)
        self.text(1220, 32, source, 17, self.sub, align="right")
        self.line((60, 75, 1220, 75))

    def footer(self, label, position):
        self.line((60, 658, 1220, 658))
        self.text(60, 676, label, 16, self.sub)
        self.line((1040, 686, 1220, 686), self.rule, 2)
        self.line((1040, 686, 1040 + 180 * position, 686), self.accent, 3)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Evidence:
    def __init__(self):
        self.step = read_json(REPORTS / "nb10/demo-r4/run.json")
        self.missions = read_json(REPORTS / "nb11/summary.json")["missions"]
        with ZipFile(REPORTS / "nb11/mission-evidence.zip") as z:
            self.ten = json.loads(z.read("live-brain/attempt-2.json"))["measurements"]
        accepted = self.missions["live-brain"]["attempts"][-1]
        self.landings = []
        for phase, lead in zip(self.ten["phases"], accepted["lead_m"], strict=True):
            # Use the Evaluator's accepted landing. The raw contact list also contains
            # very brief breaks before the swing foot has actually cleared the floor.
            (flight,) = [f for f in phase["flights"] if math.isclose(f["lead_m"], lead, abs_tol=1e-12)]
            self.landings.append((phase["side"], lead, flight["land_tick"]))
        self.seven = self.missions["seven-cm"]
        self.turn = read_json(REPORTS / "nb14/mission/attempt-2.json")["measurements"]
        groups = read_json(REPORTS / "nb03/trials-20261204T153349Z-3cf8dd8d/summary.json")["groups"]
        pushes = [v for k, v in groups.items() if k != "static"]
        self.pushes = {mode: sum(g[mode]["recovered"] for g in pushes) for mode in ("actor", "zero")}
        self.push_trials = sum(g["actor"]["trials"] for g in pushes)
        self.handoff = self.turn["turn"]["handoff"]
        samples = self.turn["turn"]["yaw_samples"]
        angle, prev = 0.0, samples[0][1]
        self.heading = []
        for tick, yaw in samples:
            if tick > self.handoff["tick"]:
                break
            angle += math.degrees(math.atan2(math.sin(yaw - prev), math.cos(yaw - prev)))
            self.heading.append((tick, angle))
            prev = yaw


@lru_cache(maxsize=55)
def model_picture(directory, index, crop, width, height):
    with Image.open(directory / "model" / f"g1-{index:03}.png") as raw:
        return raw.crop(crop).resize((u(width), u(height)), Image.Resampling.LANCZOS)


def portrait(c, work, index, crop, box):
    x, y, w, h = box
    photo = model_picture(work, index, crop, w, h)
    c.im.paste(photo, (u(x), u(y)), photo)


def footprint(c, x, y, length, side, color):
    # The sole faces right. In plan view the two insteps are mirror images.
    outline = [
        (-0.50, -0.10),
        (-0.42, -0.18),
        (-0.28, -0.18),
        (-0.09, -0.11),
        (0.09, -0.14),
        (0.24, -0.20),
        (0.41, -0.17),
        (0.51, -0.07),
        (0.51, 0.05),
        (0.42, 0.15),
        (0.24, 0.20),
        (0.06, 0.16),
        (-0.15, 0.13),
        (-0.36, 0.16),
        (-0.47, 0.10),
    ]
    sign = 1 if side == "right" else -1
    c.poly([(x + dx * length, y + dy * length * sign) for dx, dy in outline], color)


def chapter(c, source, title):
    c.header(source)
    c.text(60, 105, title, 47, face="serif")


def cue_phase(scene, t):
    return max(0, bisect_right(scene["beats"], t) - 1)


def opening(c, scene, t, data, work):
    c.header("Unitree G1   /   本机物理仿真")
    c.dot(927, 360, 232, "#E6AA75")
    c.dot(927, 360, 250, outline="#D5BA98")
    c.line((653, 598, 1218, 598), "#C3A786")
    index = round(9 + 82 * ease(t / (scene["frames"] / FPS)))
    portrait(c, work, index, (102, 24, 572, 590), (694, 91, 438, 527))
    c.text(71, 139, "人形机器人怎样学会走路", 25, TEAL, "bold")
    c.text(62, 209, "一句话，", 89, face="serif")
    c.text(65, 318, "十个脚印", 96, face="serif")
    c.line((72, 453, 540, 453))
    c.text(73, 483, "“向前走十步，然后停稳。”", 30)
    count = min(10, int(10 * ease((t - 0.2) / 10)) + 1)
    for i in range(10):
        side = "right" if i % 2 == 0 else "left"
        footprint(c, 91 + 40 * i, 592 if i % 2 == 0 else 571, 27, side, TEAL if i < count else RULE)
    c.text(1190, 624, "G1 模型渲染", 15, SUB, align="right")


def body(c, scene, t, data, work):
    chapter(c, "NB-01 / NB-03   ·   身体观测与站立", "先让它感到自己的身体")
    c.ellipse((249, 595, 466, 615), "#DADCCE")
    portrait(c, work, 64, (62, 6, 622, 980), (222, 167, 259, 451))
    for y, end_x, end_y, text in [
        (250, 349, 260, "躯干惯性传感器"),
        (370, 358, 371, "骨盆姿态"),
        (540, 348, 586, "足底接触与载荷"),
    ]:
        c.text(64, y - 22, text, 19, SUB)
        c.line((64, y + 8, 210, y + 8, end_x, end_y), "#87A397", 1.2)
        c.dot(end_x, end_y, 4, TEAL, PAPER, 1)
    c.line((581, 193, 581, 614))
    beat = cue_phase(scene, t)
    if beat <= 1:
        c.text(638, 205, "这副身体怎样被观测？", 32, face="serif")
        for y, val, title, detail in [
            (292, "29", "驱动关节", "测量关节位置和速度"),
            (400, "02", "惯性传感器", "分别位于骨盆与躯干"),
            (508, "02", "足底载荷", "分别记录左脚与右脚"),
        ]:
            c.text(637, y, val, 51, TEAL, "mono")
            c.text(758, y, title, 26, face="bold")
            c.text(758, y + 42, detail, 19, SUB)
            c.line((637, y + 84, 1176, y + 84))
    else:
        c.text(638, 201, "受到轻推以后", 33, face="serif")
        c.text(638, 258, "同一批受推条件下的平衡恢复次数", 20, SUB)
        for j, (label, n, color) in enumerate(
            [("零修正对照", data.pushes["zero"], "#75867E"), ("神经修正", data.pushes["actor"], TEAL)]
        ):
            x = 645 + 270 * j
            c.text(x, 333, label, 22, face="bold")
            c.text(x, 376, f"{n}/{data.push_trials}", 43, color, "mono")
            for i in range(data.push_trials):
                c.dot(x + 6 + (i % 5) * 25, 473 + (i // 5) * 22, 6, color if i < n else None, color, 1)
        c.text(640, 607, "每个圆点代表一次试验，实心表示恢复。", 17, SUB)


def intent(c, scene, t, data, work):
    chapter(c, "NB-11   ·   自然语言任务", "大脑怎样读懂这句话？")
    words = [("向前走", MINT), ("十步", SUN), ("，然后", WHITE), ("停稳", MINT), ("。", WHITE)]
    x = 93
    for text, color in words:
        c.text(x, 245, text, 65, color, "serif")
        x += font("serif", 65).getlength(text) / S
    beat = cue_phase(scene, t)
    reveal = ease((t - scene["beats"][0] - 0.4) / 2.7)
    for i, (x, label, value) in enumerate(
        [(81, "方向", "向前行走"), (472, "次数", "10 次落脚"), (862, "结束条件", "双脚停稳")]
    ):
        c.line((x, 386, x + 295 * reveal, 386), c.accent if i != 1 else SUN, 2)
        if reveal > 0.22 * i:
            c.text(x, 416, label, 20, c.sub)
            c.text(x, 466, value, 37, c.ink, "bold")
    if beat >= 1:
        c.text(82, 589, "原文和目标一并保存，任务结束时逐项核对。", 22, DIM)


def control(c, scene, t, data, work):
    chapter(c, "NB-11   ·   三层控制", "迈步时，谁在做决定？")
    beat = cue_phase(scene, t)
    stations = [
        (110, "大脑", "给出任务目标"),
        (406, "小脑", "从反馈算出修正"),
        (700, "脊髓", "生成关节目标"),
        (1110, "仿真关节", "执行并返回观测"),
    ]
    for a, b in zip(stations, stations[1:]):
        c.arrow(a[0] + 28, 273, b[0] - 32, 273, "#8BA196", 2, 9)
    for i, (x, title, desc) in enumerate(stations):
        color = TEAL if i in (1, 2) else SUB
        c.dot(x, 273, 12, c.bg, color, 2)
        c.dot(x, 273, 5, color)
        c.text(x, 310, title, 34, c.ink, "bold", "center")
        c.text(x, 367, desc, 19, c.sub, align="center")
    c.line((406, 230, 406, 208, 1110, 208, 1110, 230))
    c.text(752, 183, "本机物理循环", 17, SUB, align="center")
    c.line((1109, 399, 1109, 428, 406, 428), "#88A99B", 1.6)
    c.arrow(406, 428, 406, 400, "#88A99B", 1.6)
    c.rect((630, 414, 883, 445), PAPER)
    c.text(755, 419, "姿态、速度和接触反馈", 18, TEAL, align="center")
    c.line((932, 249, 932, 297), ORANGE, 4)
    c.line((940, 249, 940, 297), ORANGE, 2)
    c.text(936, 308, "守护器", 20, ORANGE, "bold", "center")
    c.line((60, 470, 1220, 470))
    if beat == 0:
        c.text(64, 498, "脚步的训练", 20, SUB)
        c.text(64, 548, "离线示范", 34, face="serif")
        c.arrow(237, 572, 341, 572, TEAL)
        c.text(376, 548, "左右脚神经网络", 34, face="serif")
        c.arrow(664, 572, 769, 572, TEAL)
        c.text(804, 548, "冻结权重用于执行", 34, face="serif")
    elif beat == 3:
        c.text(64, 500, "每个物理步的独立检查", 20, SUB)
        c.text(64, 550, "位置  /  速度  /  力矩", 34, face="serif")
        c.arrow(545, 572, 708, 572, ORANGE)
        c.text(748, 550, "越界即锁存急停", 34, ORANGE, "bold")
    else:
        c.text(64, 496, "小脑两次决策之间", 20, SUB)
        c.text(64, 545, "20 ms", 50, TEAL, "mono")
        c.text(330, 558, "包含十个物理步", 25)
        for j in range(11):
            x = 627 + 54 * j
            c.line((x, 540, x, 579 if j in (0, 10) else 565), TEAL, 2)
        c.line((627, 557, 1167, 557), TEAL, 1.5)
        x = 627 + int((t * 3) % 10) * 54
        c.dot(x, 557, 5, ORANGE)
        c.text(626, 593, "0", 16, SUB, "mono")
        c.text(1167, 593, "20 ms", 16, SUB, "mono", "right")


@lru_cache(maxsize=3)
def step_picture(work, index):
    with Image.open(work / "clip" / f"{index:03}.jpg") as im:
        return im.resize((u(848), u(424)), Image.Resampling.LANCZOS)


def footfall(c, scene, t, data, work):
    chapter(c, "NB-10   ·   标准平地单步试验", "什么时候才算一步？")
    r = data.step
    frame = min(int(round(t * FPS)), r["frames"] - 1)
    # The recorder sampled after integrating steps 20, 40, ..., 7500.
    tick = (frame + 1) * (r["steps"] // r["frames"])
    flight = r["flights"][0]
    air = flight["first_airborne_step"] <= tick < flight["touchdown_step"]
    c.im.paste(step_picture(work, frame), (u(60), u(181)))
    c.line((484, 181, 484, 605), NIGHT)
    c.text(942, 198, "足底接触", 30, face="serif")
    for i, (name, status) in enumerate([("左脚", "支撑"), ("右脚", "离地" if air else "着地")]):
        y = 271 + i * 74
        c.dot(950, y + 15, 6, SUN if i == 1 and air else MINT)
        c.text(970, y, name, 23)
        c.text(1215, y, status, 23, SUN if i == 1 and air else MINT, "bold", "right")
        c.line((943, y + 51, 1218, y + 51))
    c.text(943, 447, "右脚最大离地高度", 18, DIM)
    c.text(943, 484, f"{flight['peak_sole_clearance_m'] * 100:.2f} cm", 36, WHITE, "mono")
    c.text(943, 559, "原速回放" if t < r["frames"] / FPS else "末帧定格", 19, SUN)
    c.line((60, 624, 908, 624), DARKRULE, 2)
    c.line((60, 624, 60 + 848 * frame / (r["frames"] - 1), 624), MINT, 3)


def ten(c, scene, t, data, work):
    chapter(c, "NB-11   ·   十步任务实测", "十步，是十次落脚")
    r = data.ten
    span = scene["beats"][1] + 1.8
    tick = r["completed_ticks"] * min(1, max(0, (t - 0.28) / span))
    x, landings = 122, 0
    c.arrow(83, 311, 1197, 311, "#B2B9AC", 1.5)
    c.text(65, 252, "左脚", 18, ORANGE)
    c.text(65, 346, "右脚", 18, TEAL)
    for i, (side, lead, land_tick) in enumerate(data.landings):
        x += 1230 * lead
        landed = tick >= land_tick
        landings += int(landed)
        right = side == "right"
        y = 356 if right else 264
        footprint(c, x, y, 70, side, (TEAL if right else ORANGE) if landed else "#D7D9CC")
        c.text(x, y + (26 if right else -43), f"{i + 1:02}", 16, SUB, "mono", "center")
    c.text(64, 411, "水平位置按实测步幅绘制，左右间距为示意。", 17, SUB)
    c.line((60, 455, 1220, 455))
    finished = landings == len(data.landings)
    for x, title, val in [
        (63, "已记录的落脚", f"{landings:02} / 10"),
        (458, "全程骨盆前移", f"{r['pelvis_dx_m'] * 100:.1f} cm" if finished else "—"),
        (878, "末尾双脚连续着地", f"{r['double_support_ticks'] * 0.002:.1f} s" if finished else "—"),
    ]:
        c.text(x, 490, title, 20, SUB)
        c.text(x, 537, val, 49, TEAL, "mono")


def evolution(c, scene, t, data, work):
    chapter(c, "NB-11   ·   七厘米落脚任务", "差了一厘米，怎样重学？")
    beat = cue_phase(scene, t)
    r = data.seven

    def scale(cm):
        return 180 + (cm - 6.5) * 280

    c.text(64, 201, "落地脚领先支撑脚的距离", 23, face="bold")
    c.dot(72, 256, 6, ORANGE)
    c.text(88, 244, "首次", 19, SUB)
    c.dot(181, 256, 6, TEAL)
    c.text(197, 244, "重试", 19, SUB)
    target_x = scale(7.0)
    c.text(target_x, 292, "目标 7 cm", 19, TEAL, "bold", "center")
    for y in range(327, 545, 14):
        c.line((target_x, y, target_x, y + 6), "#7BA290", 1.5)
    for i, (old, new) in enumerate(
        zip(r["attempts"][0]["lead_m"], r["attempts"][1]["lead_m"], strict=True)
    ):
        y = 354 + 83 * i
        c.text(64, y - 12, ("左脚", "右脚", "左脚")[i], 19, SUB)
        c.line((scale(6.5), y, scale(8.5), y), RULE)
        if beat >= 1:
            a = scale(old * 100)
            c.dot(a, y, 8, ORANGE, PAPER, 1)
            c.text(a, y - 34, f"{old * 100:.2f}", 17, ORANGE, "mono", "center")
        if beat >= 4:
            b = scale(new * 100)
            c.arrow(a - 13, y, b + 12, y, TEAL, 1.5)
            c.dot(b, y, 8, TEAL, PAPER, 1)
            c.text(b, y - 34, f"{new * 100:.2f}", 17, TEAL, "mono", "center")
    for v in (6.5, 7.0, 7.5, 8.0, 8.5):
        x = scale(v)
        c.line((x, 552, x, 561), SUB)
        c.text(x, 574, f"{v:.1f}", 17, SUB, "mono", "center")
    c.text(753, 606, "厘米", 17, SUB, align="right")
    c.line((810, 199, 810, 617))
    c.text(859, 200, "版本怎样更新", 25, face="bold")
    for i, (label, detail) in enumerate(
        [
            ("保存失败记录", "保留目标和实测落点"),
            ("隔离训练候选", "进化者选择落点课程"),
            ("独立评估", f"{r['rounds'][0]['passed_cases']} / {r['rounds'][0]['trials']} 项通过"),
            ("重跑原任务", "两次任务之间切换版本"),
        ]
    ):
        y = 287 + 86 * i
        if i < 3:
            c.line((874, y + 10, 874, y + 89), RULE, 2)
        reached = beat >= i + 1
        c.dot(874, y + 8, 7, TEAL if reached else PAPER, TEAL if reached else "#8C9B91", 2)
        c.text(900, y - 6, label, 23, INK if reached else SUB, "bold")
        if reached:
            c.text(900, y + 32, detail, 17, SUB)


def turn(c, scene, t, data, work):
    chapter(c, "NB-14   ·   转身后前进", "转过半圈，再迈一步")
    r = data.turn
    b = scene["beats"]
    p = max(0, min(1, (t - b[0]) / (b[2] - b[0] - 0.3)))
    idx = round(p * (len(data.heading) - 1))
    theta = data.heading[idx][1]
    cx, cy, rad = 304, 383, 150
    for i in range(72):
        a = 2 * math.pi * i / 72
        inner = rad - (13 if i % 6 == 0 else 6)
        c.line(
            (
                cx + inner * math.cos(a),
                cy - inner * math.sin(a),
                cx + rad * math.cos(a),
                cy - rad * math.sin(a),
            ),
            DIM if i % 6 == 0 else DARKRULE,
            1.4,
        )
    arc = [
        (cx + (rad - 21) * math.cos(math.radians(v)), cy - (rad - 21) * math.sin(math.radians(v)))
        for v in range(max(1, int(max(0, theta))) + 1)
    ]
    if len(arc) > 1:
        c.line(tuple(k for pt in arc for k in pt), MINT, 2.5)
    a = math.radians(theta)
    c.arrow(cx, cy, cx + 112 * math.cos(a), cy - 112 * math.sin(a), SUN, 4, 17)
    c.dot(cx, cy, 5, WHITE)
    c.text(cx, 579, f"{theta:.2f}°", 35, MINT, "mono", "center")
    c.text(cx, 630, "骨盆累计左转角", 16, DIM, align="center")
    left, right, top, bottom = 624, 1198, 255, 451
    c.text(left, 198, "骨盆航向的实测轨迹", 25, WHITE, "bold")
    for value in (0, 90, 180):
        y = bottom - (bottom - top) * value / 190
        c.line((left, y, right, y), DARKRULE)
        c.text(left - 13, y - 9, f"{value}°", 15, DIM, "mono", "right")
    last_tick = data.heading[-1][0]
    points = []

    def project(pair):
        tick, angle = pair
        return left + (right - left) * tick / last_tick, bottom - (bottom - top) * angle / 190

    for i in range(0, idx + 1, 12):
        points.extend(project(data.heading[i]))
    points.extend(project(data.heading[idx]))
    c.line(tuple(points), MINT, 2.4)
    x, y = project(data.heading[idx])
    c.dot(x, y, 4, SUN)
    c.text(left, 469, "0 s", 16, DIM, "mono")
    c.text(right, 469, f"{last_tick * 0.002:.1f} 仿真秒", 16, DIM, align="right")
    if t >= b[2]:
        c.line((left, 518, right, 518))
        lead = r["phases"][0]["flights"][0]["lead_m"] * 100
        c.text(left, 550, "沿新朝向落脚", 22, DIM)
        c.text(right, 534, f"{lead:.2f} cm", 40, SUN, "mono", "right")


def closing(c, scene, t, data, work):
    c.header("项目验证范围   /   截至 NB-14")
    c.text(62, 123, "这些脚印留在哪里？", 45, face="serif")
    c.dot(978, 370, 202, "#DCE4D2")
    c.ellipse((855, 608, 1099, 628), "#D2D9C9")
    index = round(112 - 65 * ease(t / (scene["frames"] / FPS)))
    portrait(c, work, index, (65, 6, 615, 978), (844, 142, 270, 477))
    beat = cue_phase(scene, t)
    for i, (title, desc, marker) in enumerate(
        [
            ("标准平地仿真", "十步停稳，转身后沿新朝向迈步。", TEAL),
            (
                "起伏地面仿真",
                f"十步任务试了 {len(data.missions['uneven-resumed']['rounds'])} 轮，候选均未通过验收。",
                ORANGE,
            ),
            ("真实机器人", "硬件运动能力待验证。", SUB),
        ]
    ):
        if i == 0 or beat >= 1:
            y = 232 + i * 123
            c.line((65, y - 16, 722, y - 16))
            c.dot(75, y + 11, 6, marker)
            c.text(95, y - 4, title, 26, marker, "bold")
            c.text(95, y + 44, desc, 22)
    if beat >= 2:
        c.text(978, 632, "Unitree G1 模型", 15, SUB, align="center")


SCENES = {
    fn.__name__: fn for fn in (opening, body, intent, control, footfall, ten, evolution, turn, closing)
}
SOURCES = {
    "opening": "NeuroBot v0.2     /     产品讲解",
    "body": "站立小脑  ·  PPO 强化学习，左右踝神经修正",
    "intent": "任务入口  ·  大脑保存指令，运行时按目标验收",
    "control": "实线为执行方向，返回线为身体反馈",
    "footfall": "MuJoCo 仿真实录  ·  全身和足部为同一次试验的同步视角",
    "ten": "MuJoCo 标准平地  ·  默认八厘米步幅，左右脚复用同一对模型",
    "evolution": "结构化原目标  ·  本地课程规划  ·  标准平地",
    "turn": "航向曲线按原始遥测展开，时间为仿真时间",
    "closing": "项目记录  ·  NB-03、NB-10、NB-11、NB-14",
}


def frame_image(scene, frame, edit, work, evidence):
    key = scene["id"]
    canvas = Sheet(dark=key in ("intent", "footfall", "turn"))
    SCENES[key](canvas, scene, frame / FPS, evidence, work)
    canvas.footer(SOURCES[key], (scene["frame"] + frame + 1) / edit["frames"])
    return canvas.im
