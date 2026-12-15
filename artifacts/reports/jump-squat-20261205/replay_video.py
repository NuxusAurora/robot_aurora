"""Render one frozen trial from quiet standing through its first touchdown."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from squat_metrics import DT, JumpActor, STAND_TICKS, rollout

STRIDE = 4
FPS = 50
WIDTH, HEIGHT = 640, 480
PANEL_WIDTH = 300


def ass_time(frame):
    cs = frame * 100 // FPS
    return f'{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}'


def phase_label(step, facts, flight):
    if step <= STAND_TICKS:
        return '准备站立'
    if step < facts['bottom_step']:
        return '双脚下蹲'
    if step == facts['bottom_step']:
        return '下蹲最低点'
    if step < flight['takeoff_step']:
        return '伸髋、伸膝蹬地'
    if step < flight['verified_steps'] or flight['ended'] != 'foot_touchdown':
        return '双脚腾空'
    return '首次触地'


def subtitles(steps, frames, row, path):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH + PANEL_WIDTH}
PlayResY: {HEIGHT}
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Panel,Noto Sans CJK SC,21,&H00EDF5F5,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    lines = [header]
    def label(start, end, top, size, content, color='EDF5F5'):
        bgr = color[4:] + color[2:4] + color[:2]
        style = rf'{{\pos({WIDTH+21},{top})\fs{size}\1c&H{bgr}&}}'
        lines.append(f'Dialogue: 0,{ass_time(start)},{ass_time(end)},Panel,,0,0,0,,{style}{content}\n')

    label(0, len(steps), 23, 21, 'G1 原地下蹲跳')
    label(0, len(steps), 434, 16, 'MuJoCo 仿真 · 0.4 倍速', 'A9C0C4')
    lines.append(f'Dialogue: 0,{ass_time(0)},{ass_time(len(steps))},Panel,,0,0,0,,'
                 r'{\pos(16,304)\fs16\bord1}足部特写'+'\n')
    for i, step in enumerate(steps):
        phase = phase_label(step, row['technique'], row['flight'])
        label(i, i+1, 80, 29, phase, '97DEC3')
        if step < STAND_TICKS:
            continue
        f = frames[step-STAND_TICKS]
        elapsed = max(0., (step-STAND_TICKS)*DT)
        label(i, i+1, 130, 20, f'动作时间  {elapsed:.3f} 秒')
        label(i, i+1, 196, 20, f'膝屈角  {np.degrees(f["knee"].mean()):.1f}°')
        label(i, i+1, 230, 20, f'重心相对站姿  {(f["com_z"]-frames[0]["com_z"])*100:+.1f} cm')
        label(i, i+1, 264, 20, f'最低足底间隙  {max(0., f["sole_gap"])*1000:.1f} mm')
        label(i, i+1, 326, 19, f'两脚脚跟合力  {sum(f["loads"][::2]):.0f} N')
        label(i, i+1, 359, 19, f'两脚前掌合力  {sum(f["loads"][1::2]):.0f} N')
    path.write_text(''.join(lines), encoding='utf-8')


def render(directory, verification, output):
    row = json.loads((verification/'squat.json').read_bytes())
    trial = row['trials'][0]
    if not trial['technique']['passed'] or output.exists():
        raise ValueError('expected an accepted takeoff and a new video path')
    actor = JumpActor.load(directory/'technique.npy', row['sha256'])
    with np.load(verification/'squat-trace.npz', allow_pickle=False) as saved:
        frames = saved['frames']
    # Include each measured landmark, even if it lies between normal video samples.
    # Choose the nearest 8-ms frame slot to retain uniform playback time.
    begin, last = STAND_TICKS-72, trial['flight']['verified_steps']
    steps = list(range(begin, last+1, STRIDE))
    for event in [trial['technique']['bottom_step'], trial['flight']['takeoff_step'], last]:
        steps[min(len(steps)-1, round((event-begin)/STRIDE))] = event
    wanted = set(steps)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 97., -5., 2.12
    camera.lookat[:] = (0., 0., .66)
    foot_camera = mujoco.MjvCamera()
    foot_camera.azimuth, foot_camera.elevation, foot_camera.distance = 97., -4., .77
    foot_camera.lookat[:] = (.035, 0., .023)
    renderer = None
    count = 0
    with TemporaryDirectory() as tmp:
        sub = Path(tmp)/'labels.ass'
        subtitles(steps, frames, trial, sub)
        command = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-f','rawvideo',
                   '-pixel_format','rgb24','-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),
                   '-i','pipe:0','-vf',f'pad={WIDTH+PANEL_WIDTH}:{HEIGHT}:0:0:0x17282D,ass={sub}',
                   '-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            def observe(env):
                nonlocal renderer, count
                if env.steps not in wanted:
                    return
                if renderer is None:
                    renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
                renderer.update_scene(env.data, camera=camera)
                full = renderer.render().copy()
                renderer.update_scene(env.data, camera=foot_camera)
                feet = renderer.render()
                full[329:453,12:264] = (173,196,197)
                full[331:451,14:262] = feet[180:300,196:444]
                encoder.stdin.write(full.tobytes())
                count += 1
            try:
                flight = rollout(actor, trial['seed'], observe)
            finally:
                encoder.stdin.close()
                if renderer is not None:
                    renderer.close()
            if encoder.wait() or count != len(steps) or flight != trial['flight']:
                raise RuntimeError('render differs from verified trial')


def chart(verification, output):
    series = []
    for name in ('previous', 'squat'):
        with np.load(verification/f'{name}-trace.npz', allow_pickle=False) as saved:
            frames = saved['frames']
        row = json.loads((verification/f'{name}.json').read_bytes())['trials'][0]
        series.append(((frames['step']-STAND_TICKS)*DT, (frames['com_z']-frames[0]['com_z'])*100,
                       row['technique']['bottom_step']-STAND_TICKS, row['flight']['takeoff_step']-STAND_TICKS))
    xmax = np.ceil(max(x[-1] for x, *_ in series)*2)/2
    low = 2*np.floor(min(min(y) for _,y,*_ in series)/2)
    high = max(2., 2*np.ceil(max(max(y) for _,y,*_ in series)/2))
    def px(t):
        return 38 + 560*t/xmax
    def py(z):
        return 21 + 145*(high-z)/(high-low)
    marks = []
    for level in np.arange(low, high+1, 2.):
        marks.extend([f'<line class="grid" x1="38" x2="598" y1="{py(level)}" y2="{py(level)}"/>',
                      f'<text x="30" y="{py(level)+4}" text-anchor="end">{level:g}</text>'])
    for t in np.arange(0., xmax+.01, .5):
        marks.append(f'<text x="{px(t)}" y="188" text-anchor="middle">{t:g}</text>')
    for name,(x,y,bottom,takeoff) in zip(('old','new'), series, strict=True):
        indices = sorted({*range(0,len(x),4),len(x)-1,bottom,takeoff})
        points = ' '.join(f'{px(x[i]):.2f},{py(y[i]):.2f}' for i in indices)
        marks.append(f'<polyline class="{name} line" points="{points}"/>')
        marks.append(f'<circle class="{name} marker" cx="{px(x[bottom])}" cy="{py(y[bottom])}" r="4.2"/>')
        tx,ty = px(x[takeoff]),py(y[takeoff])
        marks.append(f'<path class="{name} marker" d="M{tx} {ty-5}l5 5 -5 5 -5 -5z"/>')
    css = """
      *{box-sizing:border-box}body{margin:0;color:var(--foreground,#202d34);font-family:var(--font-sans,sans-serif)}
      figure{margin:0}header{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap}
      strong{font-size:15px}small,figcaption{font-size:12px;color:var(--muted-foreground,#63717a)}
      svg{width:100%;height:208px;display:block;overflow:visible}svg text{fill:var(--muted-foreground,#63717a);font:12px sans-serif}
      .grid{stroke:var(--border,#d6e0e2);stroke-width:1}.old{color:var(--chart-2,#a96c23)}
      .new{color:var(--chart-1,#087e79)}.line{fill:none;stroke:currentColor;stroke-width:2.6;stroke-linejoin:round}
      .old.line{stroke-dasharray:5 3}.marker{fill:currentColor}.key{white-space:nowrap;margin-left:12px}
    """
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>下蹲到起跳的重心轨迹</title><style>{css}</style><figure>
    <header><strong>全身重心相对站姿的高度（厘米）</strong><small>
    <span class="key old">┄ 上一版</span><span class="key new">━ 下蹲起跳</span></small></header>
    <svg viewBox="0 0 620 208" role="img" aria-label="同一预留初态下，从站立到首次触地的全身重心轨迹">
    {''.join(marks)}<text x="603" y="204" text-anchor="end">动作时间（秒）</text></svg>
    <figcaption>圆点为承重下蹲最低点，菱形为双脚离地。两条曲线均止于本次首次触地。</figcaption>
    </figure></html>"""
    with output.open('x', encoding='utf-8') as stream:
        stream.write(html)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('verification', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--chart', type=Path)
    args = cli.parse_args()
    render(args.directory, args.verification, args.output)
    if args.chart:
        chart(args.verification, args.chart)
