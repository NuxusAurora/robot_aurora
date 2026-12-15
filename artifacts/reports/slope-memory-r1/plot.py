"""Render the figures from verifier output with the system Pillow installation."""
import json
import math
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = '#193343', '#495f6b', '#dce5e9'
BLUE, GREEN, ORANGE = '#286783', '#197864', '#ab592c'
ARMS = {'flat': ('从平地起步', '#61737e'), 'weights': ('继承权重', BLUE),
        'experience': ('继承权重和记录', GREEN)}


def font(size, bold=False):
    face = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{face}.ttc', size, index=2)


def drift(rows):
    image = Image.new('RGB', (1100, 495), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((33, 16), '支撑脚的位移随一步的进度累积', font=font(33, True), fill=INK)
    draw.text((33, 72), '同一份 1° 权重在两种坡面各走四步。实线是均值，色带是范围。', font=font(20), fill=MUTED)
    x = lambda fraction: 108 + 882*fraction
    y = lambda mm: 405 - mm*12.9
    for mm in (0, 5, 10, 15, 20):
        draw.line((x(0), y(mm), x(1), y(mm)), fill=GRID, width=1)
        draw.text((90,y(mm)), str(mm), font=font(18), fill=MUTED, anchor='rm')
    for grade,color,fill in [(1.,BLUE,'#d5e7ed'), (2.,ORANGE,'#f2dccb')]:
        group = [r['drift_mm_at_5pct'] for r in rows if r['degrees'] == grade]
        samples = list(zip(*group))
        low = [(x(i/20),y(min(v))) for i,v in enumerate(samples)]
        high = [(x(i/20),y(max(v))) for i,v in enumerate(samples)]
        line = [(x(i/20),y(mean(v))) for i,v in enumerate(samples)]
        draw.polygon(low + high[::-1], fill=fill)
        draw.line(line, fill=color, width=4)
        draw.text((x(1)+10,line[-1][1]), f'{grade:g}°', font=font(23,True), fill=color, anchor='lm')
    for px in range(int(x(0)), int(x(1)), 15):
        draw.line((px,y(15),min(px+8,x(1)),y(15)), fill='#a23e23', width=2)
    draw.text((x(.03),y(15)-7), '验收上限 15 毫米', font=font(17), fill='#963a23', anchor='ls')
    draw.text((34,111),'水平位移（毫米）',font=font(17),fill=MUTED)
    for pct in (0,25,50,75,100):
        draw.text((x(pct/100),415), f'{pct}%', font=font(18), fill=MUTED, anchor='ma')
    draw.text((550,453), '单步进度', font=font(20), fill=INK, anchor='ma')
    image.save(HERE/'drift.png', optimize=True)


def costs(rows):
    image = Image.new('RGB', (1100, 635), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((33,16),'首次通过 2° 验收的成本',font=font(33,True),fill=INK)
    draw.text((33,70),'包含训练、筛选和独立验收。条末显示物理步数及训练试验次数。',font=font(20),fill=MUTED)
    seeds = sorted({row['seed'] for row in rows})
    largest = max((r['cost'] or r['training_ticks']+r['qualification_ticks']) for r in rows)
    interval = max(100000, math.ceil(largest/5/100000)*100000)
    xmax = math.ceil(largest/interval)*interval
    x = lambda v: 278 + 579*v/xmax
    for mark in range(0,xmax+1,interval):
        draw.line((x(mark),121,x(mark),540),fill=GRID)
        draw.text((x(mark),550),f'{mark/10000:g}',font=font(18),fill=MUTED,anchor='ma')
    for i,seed in enumerate(seeds):
        top = 148+144*i
        draw.text((31,top+35),str(seed),font=font(22,True),fill=INK,anchor='lm')
        for j,(arm,(label,color)) in enumerate(ARMS.items()):
            r = next(r for r in rows if r['arm']==arm and r['seed']==seed)
            y = top+37*j
            end = x(r['cost'] or r['training_ticks']+r['qualification_ticks'])
            draw.text((104,y),label,font=font(19),fill=INK,anchor='lm')
            draw.rectangle((x(0),y-6,end,y+6),fill=color if r['cost'] else GRID)
            value = f"{r['cost']:,}" if r['cost'] else '未达标'
            draw.text((end+10,y),f"{value} · {r['trained']} 次",font=font(18,True),fill=INK,anchor='lm')
    draw.text((30,111),'种子',font=font(17),fill=MUTED)
    draw.text(((x(0)+x(xmax))/2,594),'仿真物理步数（万步）',font=font(20),fill=INK,anchor='ma')
    image.save(HERE/'learning-cost.png',optimize=True)


if __name__ == '__main__':
    data = json.loads((HERE/'verification.json').read_bytes())
    drift(data['diagnosis'])
    costs(data['study'])
