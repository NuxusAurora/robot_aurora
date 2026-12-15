"""Set a silent picture edit at a comfortable Mandarin reading pace."""

import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
FPS = 25
SHOTS = {
    "opening": "G1 模型与开头的十步指令。",
    "body": "在身体上依次标出关节、惯性传感器和足底，随后显示受推试验结果。",
    "intent": "从输入的原话提取方向、落脚数和结束条件。",
    "control": "沿三层控制链展开，在执行器前标出守护器的独立检查。",
    "footfall": "原速单步录像，接触指示随右脚离地和落地切换。",
    "ten": "按实测时序显出十次左右落脚，再显示骨盆位移和末尾保持时间。",
    "evolution": "首次实测落点上尺。进化者单独出镜，保留原指令和三个落点，再切训练。评估器独立验收后，重试画面回到同一把尺。",
    "turn": "用实测航向画出左转半圈的轨迹，随后标出转身后的落脚。",
    "closing": "交代验证范围后回到十步全身镜头。末句在第九步说完。第十步脚落地时亮起「十」，保留落脚声，空一拍。确认停稳且双脚持续着地满两秒后亮起「停稳」，切黑。",
}


def phrases(line, limit=27):
    clauses = re.findall(r"[^，。！？、]+[，。！？、]*[”’]?|[”’]+", line)
    cuts, current = [], ""
    for clause in clauses:
        if current and len(current + clause) > limit:
            cuts.append(current)
            current = ""
        current += clause
    if current:
        cuts.append(current)
    if "".join(cuts) != line:
        raise ValueError(f"unhandled punctuation in {line}")
    return cuts


def make_edit(story):
    scene_start = 0
    scenes = []
    for entry in story:
        cues, beats = [], []
        cursor = 15
        for line in entry["lines"]:
            beats.append(cursor / FPS)
            for phrase in phrases(line):
                units = len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", phrase))
                pauses = 0.14 * len(re.findall(r"[，、]", phrase)) + 0.27 * len(
                    re.findall(r"[。？！]", phrase)
                )
                frames = round(max(1.45, units / 4.65 + pauses) * FPS)
                start = scene_start + cursor
                cues.append(dict(first=start, end=start + frames, text=phrase))
                cursor += frames + 2
            cursor += 4
        length = max(
            cursor + (30 if entry["id"] == "closing" else 14), round(FPS * entry.get("min_seconds", 0))
        )
        scenes.append(
            dict(
                id=entry["id"],
                title=entry["title"],
                frame=scene_start,
                frames=length,
                beats=beats,
                cues=cues,
            )
        )
        scene_start += length
    return dict(fps=FPS, frames=scene_start, scenes=scenes)


def timecode(frame, milliseconds=False):
    ms = round(1000 * frame / FPS)
    sec, ms = divmod(ms, 1000)
    minutes, sec = divmod(sec, 60)
    if milliseconds:
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02}:{minutes:02}:{sec:02},{ms:03}"
    return f"{minutes:02}:{sec:02}"


def subtitles(edit):
    cues = [c for scene in edit["scenes"] for c in scene["cues"]]
    return "".join(
        f"{i}\n{timecode(c['first'], True)} --> {timecode(c['end'], True)}\n{c['text']}\n\n"
        for i, c in enumerate(cues, 1)
    )


def manuscript(story, edit):
    lines = [
        "NeuroBot｜一句话，十个脚印",
        "第一人称配音稿",
        "",
        "录音时只读每段空行下的正文。时间是剪辑参考，句间可以自然停顿。",
        "",
    ]
    for entry, scene in zip(story, edit["scenes"], strict=True):
        end = scene["frame"] + scene["frames"]
        lines.extend(
            [
                f"【{timecode(scene['frame'])}–{timecode(end)}　{entry['title']}】",
                "画面提示　" + SHOTS[entry["id"]],
                "",
                *entry["lines"],
                "",
            ]
        )
    return "\n".join(lines)


def read_story():
    return json.loads((HERE / "story.json").read_text(encoding="utf-8"))
