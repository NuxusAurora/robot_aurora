"""Local operator workbench for the G1 simulation."""
import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import font as tkfont, ttk

import numpy as np

from apps.runtime.experiment_review import review_options
from apps.runtime.diagnostics import failure_reason
from apps.workbench.camera import HEIGHT, WIDTH
from apps.workbench.evidence import defect_text
from apps.workbench.records import (SKILLS, STATUS, diagnostic_sections, objective_text, proposal_sections,
                                    read_record, reported_missions)
from apps.workbench.session import MissionSession

BG, PANEL, FIELD, LINE = '#111815', '#1a2320', '#131d19', '#34443c'
INK, NOTE, MINT, BUTTON = '#e7eee9', '#aabbb0', '#91d7b6', '#bcebd1'
SUPPORT = {(True, True): '双脚着地', (True, False): '左脚着地',
           (False, True): '右脚着地', (False, False): '双脚离地'}
POLL_MS = 25


def create_root():
    # The relocatable Python build's Xlib looks for its locale tables under its build prefix.
    locale_dir = Path('/usr/share/X11/locale')
    if sys.platform.startswith('linux') and (locale_dir / 'locale.dir').is_file():
        os.environ.setdefault('XLOCALEDIR', str(locale_dir))
    return tk.Tk()


def configure_style(root):
    families = {name.lower(): name for name in tkfont.families(root)}
    preferred = ('Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'WenQuanYi Zen Hei', 'song ti', 'fangsong ti')
    family = next((families[name.lower()] for name in preferred if name.lower() in families), 'sans-serif')
    root.tk.globalsetvar('neurobot_font_family', family)
    style = ttk.Style(root)
    if 'clam' in style.theme_names():
        style.theme_use('clam')
    style.configure('Workbench.TCombobox', padding=5, background=LINE, bordercolor=LINE,
                    arrowcolor=MINT, arrowsize=12, lightcolor=LINE, darkcolor=LINE)
    style.map('Workbench.TCombobox', fieldbackground=[('readonly', FIELD)], foreground=[('readonly', INK)],
              selectbackground=[('readonly', FIELD)], selectforeground=[('readonly', INK)])
    style.configure('Workbench.Vertical.TScrollbar', background=LINE, troughcolor=PANEL, arrowsize=10,
                    bordercolor=PANEL, lightcolor=LINE, darkcolor=LINE, arrowcolor=MINT)


def font(parent, size=11, bold=False):
    family = parent.tk.globalgetvar('neurobot_font_family')
    # The bundled Linux Tk can use X11's native 16/24 px Chinese bitmap fonts.
    pixels = (24 if size >= 14 else 16) if family in ('song ti', 'fangsong ti') else round(size * 1.43)
    return (family, -pixels, 'bold' if bold else 'normal')


def label(parent, text='', *, size=11, color=INK, bold=False, variable=None):
    return tk.Label(parent, text=text, textvariable=variable, bg=parent['bg'], fg=color,
                    anchor='w', justify='left', font=font(parent, size, bold))


def button(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, font=font(parent, bold=True),
                     bg=BUTTON if primary else LINE, fg=BG if primary else INK,
                     activebackground=MINT, activeforeground=BG, disabledforeground='#789086',
                     relief='flat', borderwidth=0, highlightthickness=1, highlightcolor=MINT,
                     highlightbackground=LINE, padx=13, pady=4, cursor='hand2')


def arrange_buttons(first, second, on_layout=None):
    bar = first.master
    first.grid(row=0, column=0, sticky='w')
    second.grid(row=0, column=1, sticky='w', padx=(6, 0))

    def layout(_event):
        stacked = first.winfo_reqwidth() + 6 + second.winfo_reqwidth() > bar.winfo_width()
        if stacked:
            second.grid_configure(row=1, column=0, padx=0, pady=(2, 0))
        else:
            second.grid_configure(row=0, column=1, padx=(6, 0), pady=0)
        if on_layout:
            on_layout(stacked)

    for widget in (bar, first, bar.master):
        widget.bind('<Configure>', layout, add='+')


def panel(parent):
    return tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE)


def enable_panel_zoom(panel):
    fonts = {}
    offset = 0

    def scalable(descriptor):
        family, size, weight = panel.tk.splitlist(str(descriptor))
        key = (family, int(size), weight)
        if key not in fonts:
            fonts[key] = tkfont.Font(root=panel, family=family, size=int(size), weight=weight)
        return fonts[key]

    def resize(event):
        nonlocal offset
        delta = {4: 120, 5: -120}.get(event.num, event.delta)
        if delta:
            steps = int(delta / 120) or (1 if delta > 0 else -1)
            new_offset = max(-4, min(16, offset + 2 * steps))
            if new_offset != offset:
                offset = new_offset
                for (_, base_size, _), named in fonts.items():
                    named.configure(size=base_size - offset)  # Tk uses negative sizes for pixels.
        return 'break'

    panel.bind('<Control-MouseWheel>', resize)
    # Tk 8.6 on X11 delivers the wheel as buttons. Newer Tk emits MouseWheel.
    if tk.TkVersion < 8.7 and panel.tk.call('tk', 'windowingsystem') == 'x11':
        panel.bind('<Control-Button-4>', resize)
        panel.bind('<Control-Button-5>', resize)
    widgets = [panel]
    while widgets:
        widget = widgets.pop()
        widgets.extend(widget.winfo_children())
        if widget is not panel:
            widget.bindtags((str(panel), *widget.bindtags()))
        if 'font' in widget.keys():
            named = scalable(widget.cget('font'))
            widget.configure(font=named)
            if isinstance(widget, ttk.Combobox):
                widget.option_add(f'*{str(widget).lstrip(".")}*Listbox.font', named)
        if isinstance(widget, tk.Text) and 'heading' in widget.tag_names():
            widget.tag_configure('heading', font=scalable(widget.tag_cget('heading', 'font')))


def report(parent):
    wrap = tk.Frame(parent, bg=PANEL)
    wrap.pack(fill='both', expand=True)
    text = tk.Text(wrap, bg=PANEL, fg=INK, wrap='char', relief='flat', highlightthickness=0,
                   font=font(parent), width=1, height=2, padx=0, pady=0, spacing2=4, spacing3=4, state='disabled')
    scroll = ttk.Scrollbar(wrap, orient='vertical', command=text.yview, style='Workbench.Vertical.TScrollbar')

    def scroll_range(start, end):
        scroll.set(start, end)
        if float(start) > 0 or float(end) < 1:
            scroll.grid(row=0, column=1, sticky='ns')
        else:
            scroll.grid_remove()

    wrap.rowconfigure(0, weight=1)
    wrap.columnconfigure(0, weight=1)
    text.grid(row=0, column=0, sticky='nsew')
    text.configure(yscrollcommand=scroll_range)
    text.tag_configure('heading', foreground=MINT, font=font(parent, 10, True), spacing1=10, spacing3=4)
    return text


def show_sections(widget, sections):
    widget.configure(state='normal')
    widget.delete('1.0', 'end')
    for heading, body in sections:
        if heading:
            widget.insert('end', heading + '\n', 'heading')
        widget.insert('end', str(body) + '\n')
    widget.configure(state='disabled')
    widget.yview_moveto(0)


class Workbench:
    def __init__(self, root, registry, arguments):
        self.root, self.registry, self.arguments = root, registry, list(arguments)
        self.session = self.directory = self.record = self.record_stamp = None
        self.worker_error = None
        self.frame = self.idle_pixels = self.photo = self.draw_job = None
        self.fullscreen = self.closing = self.interrupting = False
        self.status = tk.StringVar(root, '等待指令')
        self.caption = tk.StringVar(root, '正在加载 G1 初始姿态')
        self.feedback = tk.StringVar(root, '等待姿态反馈')
        self.control = tk.StringVar(root, '等待执行状态')
        configure_style(root)
        root.title('NeuroBot 工作台')
        root.configure(bg=BG)
        root.geometry(f'{min(1320, root.winfo_screenwidth()-32)}x{min(740, root.winfo_screenheight()-72)}')
        root.minsize(760, 480)
        self.page = tk.Frame(root, bg=BG, padx=16, pady=12)
        self.page.pack(fill='both', expand=True)
        for column, weight in enumerate((10, 17, 10)):
            self.page.columnconfigure(column, weight=weight, uniform='main')
        self.page.rowconfigure(1, weight=1)
        self.route = tk.Canvas(self.page, height=42, bg=BG, highlightthickness=0)
        self.route.grid(row=0, column=0, columnspan=3, sticky='ew')
        self.route.bind('<Configure>', self._draw_route)
        self.brain = panel(self.page)
        self.brain.grid(row=1, column=0, sticky='nsew', padx=(0, 6))
        left = tk.Frame(self.brain, bg=PANEL, padx=14, pady=12)
        left.pack(fill='both', expand=True)
        label(left, '大脑', size=17, bold=True).pack(fill='x')
        label(left, '用户指令', color=NOTE).pack(fill='x', pady=(12, 3))
        self.input = tk.Text(left, height=3, width=1, wrap='char', font=font(left, 12),
                             bg=FIELD, fg=INK, insertbackground=INK, relief='flat', padx=8, pady=6,
                             highlightthickness=1, highlightcolor=MINT, highlightbackground=LINE,
                             undo=True, takefocus=True)
        self.input.pack(fill='x')
        actions = tk.Frame(left, bg=PANEL)
        actions.pack(fill='x', pady=(8, 10))
        self.send = button(actions, '发送指令', self.submit, True)
        self.stop = button(actions, '中断', self.interrupt)
        arrange_buttons(self.send, self.stop, self._fit_editor)
        self.stop.configure(state='disabled')
        label(left, variable=self.status, color=MINT, bold=True).pack(fill='x', pady=(4, 6))
        self.brain_text = report(left)
        self.input.bind('<Control-Return>', self.submit)

        self.camera_panel = panel(self.page)
        self.camera_panel.grid(row=1, column=1, sticky='nsew', padx=6)
        self.camera_panel.columnconfigure(0, weight=1)
        self.camera_panel.rowconfigure(1, weight=1)
        self.camera_title = label(self.camera_panel, '机器人运行画面', size=17, bold=True)
        self.camera_title.grid(row=0, column=0, sticky='ew', padx=14, pady=(12, 10))
        self.canvas = tk.Canvas(self.camera_panel, width=1, height=1, bg='#101715', highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky='nsew')
        self.image_item = self.canvas.create_image(0, 0)
        self.empty_message = self.canvas.create_text(0, 0, fill=NOTE, font=font(self.canvas, 12),
                                                     justify='center', text='正在加载仿真画面')
        self.canvas.bind('<Configure>', lambda _: self.schedule_draw())
        self.expand = button(self.canvas, '全屏', self.toggle_fullscreen)
        self.expand.place(relx=1, x=-10, y=10, anchor='ne')
        self.camera_footer = label(self.camera_panel, variable=self.caption, color=NOTE, size=10)
        self.camera_footer.grid(row=2, column=0, sticky='ew', padx=12, pady=7)

        self.evolver = panel(self.page)
        self.evolver.grid(row=1, column=2, sticky='nsew', padx=(6, 0))
        right = tk.Frame(self.evolver, bg=PANEL, padx=14, pady=12)
        right.pack(fill='both', expand=True)
        label(right, '进化者', size=17, bold=True).pack(fill='x')
        label(right, '能力上报与实验日志', color=NOTE).pack(fill='x', pady=(12, 3))
        self.history = ttk.Combobox(right, state='readonly', width=1, font=font(right, 10),
                                    style='Workbench.TCombobox')
        self.history.pack(fill='x', pady=(0, 8))
        self.history.bind('<<ComboboxSelected>>', lambda _: self.show_proposal())
        self.review_actions = tk.Frame(right, bg=PANEL)
        self.approve = button(self.review_actions, '批准', lambda: self.decide('approve'), True)
        self.reject = button(self.review_actions, '拒绝', lambda: self.decide('reject'))
        arrange_buttons(self.approve, self.reject)
        self.proposals = report(right)
        enable_panel_zoom(self.brain)
        enable_panel_zoom(self.evolver)
        self.history_records = []
        self.load_history()

        self.lower = tk.Frame(self.page, bg=BG)
        self.lower.grid(row=2, column=0, columnspan=3, sticky='ew', pady=(12, 0))
        for column, title, value in ((0, '小脑', self.feedback), (2, '脊椎 · 脊髓执行层', self.control)):
            self.lower.columnconfigure(column, weight=1, uniform='modules')
            module = panel(self.lower)
            module.grid(row=0, column=column, sticky='nsew')
            label(module, title, size=14, bold=True).pack(fill='x', padx=14, pady=(8, 2))
            detail = label(module, variable=value, color=NOTE, size=10)
            detail.pack(fill='x', padx=14, pady=(0, 10))
            detail.bind('<Configure>', lambda e: e.widget.configure(wraplength=max(1, e.width - 2)))
        label(self.lower, '→', color=NOTE, size=15).grid(row=0, column=1, padx=9)
        root.bind('<Escape>', self.escape)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after_idle(self.load_initial)
        root.after(POLL_MS, self.poll)
        self.input.focus_set()

    def _fit_editor(self, stacked):
        # Reserve room for both controls and the log in short windows.
        compact = self.brain.winfo_height() < 400
        lines = (1 if stacked else 2) if compact else 3
        if self.input.cget('height') != lines:
            self.input.configure(height=lines)
            self.input.master.configure(pady=2 if compact else 12)
            self.send.master.pack_configure(pady=(1, 1) if compact else (8, 10))

    def _draw_route(self, event):
        canvas, w = self.route, event.width
        canvas.delete('all')
        left, right, mid = w * 5 / 37, w * 32 / 37, w / 2
        canvas.create_line(left, 34, left, 17, mid-70, 17, fill=MINT)
        canvas.create_oval(left-2, 32, left+2, 36, fill=MINT, outline='')
        canvas.create_text(mid, 17, text='缺少能力时上报', fill=MINT, font=font(canvas, 10, True))
        canvas.create_line(mid+70, 17, right, 17, right, 35, fill=MINT, arrow='last')

    def load_initial(self):
        path = Path(__file__).resolve().parents[2] / 'assets/workbench/g1-idle.npz'
        with np.load(path, allow_pickle=False) as image:
            self.idle_pixels = image['rgb']
        if self.frame is None:
            self.caption.set('G1 · 默认站姿')
        self.schedule_draw()

    def set_frame(self, frame):
        self.frame = frame
        self.schedule_draw()
        if frame is None:
            self.caption.set('G1 · 默认站姿')
            self.canvas.itemconfigure(self.empty_message, text='等待仿真画面')
            self.feedback.set('等待姿态反馈')
            self.control.set('等待执行状态')
            return
        phase = {'initial': '初始姿态', 'live': '实时仿真', 'last': '本次末帧'}[frame['phase']]
        self.caption.set(f'G1 · MuJoCo　{phase}　{frame["seconds"]:.2f} s')
        if frame['camera_error']:
            self.caption.set('G1 · 默认站姿 · 实时相机不可用')
        feet = frame['feet']
        support = SUPPORT[feet['left'], feet['right']]
        policy = SKILLS.get(frame['last_policy'], frame['last_policy'])
        neural = f'本段推理 {frame["inferences"]} 次' + (f' · 最近技能「{policy}」' if policy else '')
        self.feedback.set(f'{neural}\n骨盆高度 {frame["height"]:.3f} m · {support}')
        control = frame['control']
        action = SKILLS.get(control['action'], control['action'])
        enabled = '执行器已启用' if control['actuation_enabled'] else '执行器已关闭'
        reason = f'\nGuardian · {control["stop_reason"]}' if control['stop_reason'] else ''
        self.control.set(f'{action} · 物理步 {frame["step"]} · {enabled}{reason}')

    def schedule_draw(self):
        if self.draw_job is None:
            self.draw_job = self.root.after_idle(self.draw)

    def draw(self):
        self.draw_job = None
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.canvas.coords(self.empty_message, w // 2, h // 2)
        self.canvas.itemconfigure(self.empty_message, width=max(1, w-32))
        pixels = self.idle_pixels
        if self.frame is not None and self.frame['rgb'] is not None:
            pixels = np.frombuffer(self.frame['rgb'], np.uint8).reshape(HEIGHT, WIDTH, 3)
        if pixels is None:
            self.canvas.itemconfigure(self.empty_message, state='normal')
            return
        self.canvas.itemconfigure(self.empty_message, state='hidden')
        scale = min(w / WIDTH, h / HEIGHT)
        dest_w, dest_h = max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale))
        x = np.arange(dest_w) * WIDTH // dest_w
        y = np.arange(dest_h) * HEIGHT // dest_h
        data = f'P6\n{dest_w} {dest_h}\n255\n'.encode() + pixels[y[:, None], x].tobytes()
        self.photo = tk.PhotoImage(master=self.root, data=data, format='PPM')
        self.canvas.coords(self.image_item, w // 2, h // 2)
        self.canvas.itemconfigure(self.image_item, image=self.photo)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        widgets = (self.route, self.brain, self.evolver, self.lower, self.camera_title, self.camera_footer)
        if self.fullscreen:
            for widget in widgets:
                widget.grid_remove()
            self.page.configure(padx=0, pady=0)
            self.camera_panel.grid_configure(column=0, columnspan=3, padx=0)
        else:
            self.page.configure(padx=16, pady=12)
            self.camera_panel.grid_configure(column=1, columnspan=1, padx=6)
            for widget in widgets:
                widget.grid()
        self.root.attributes('-fullscreen', self.fullscreen)
        self.expand.configure(text='收起' if self.fullscreen else '全屏')
        self.expand.focus_set()

    def escape(self, _event):
        if self.fullscreen:
            self.toggle_fullscreen()
            return 'break'

    def load_history(self):
        previous = self.history.current() if self.history_records else 0
        selected = self.history_records[previous-1][0] if previous > 0 else None
        self.history_records = reported_missions(self.registry)
        values = ['当前任务'] + [f'历史 {i} · {instruction[:40]}' for i, (_, instruction) in enumerate(self.history_records, 1)]
        self.history.configure(values=values)
        self.history.current(next((i for i, (p, _) in enumerate(self.history_records, 1) if p == selected), 0))
        self.show_proposal()

    def show_proposal(self):
        index = self.history.current()
        approve = reject = False
        try:
            record = read_record(self.history_records[index-1][0]) if index > 0 else self.record
            sections = proposal_sections(*record) if record else []
            if record:
                approve, reject = review_options(*record)
        except (OSError, ValueError, KeyError):
            sections = [('无法读取任务记录', '所选任务的日志缺失或格式无效。')]
        if approve or reject:
            self.review_actions.pack(side='bottom', fill='x', pady=4, before=self.proposals.master)
            self.approve.configure(state='normal' if approve and not self.session else 'disabled')
            self.reject.configure(state='normal' if reject and not self.session else 'disabled')
        else:
            self.review_actions.pack_forget()
        if index == 0 and self.worker_error:
            sections.insert(0, ('任务进程', self.worker_error))
        idle = '正在等待大脑解释本次指令。' if self.session else '可从上方选择历史任务，查看上报原因与实验结果。'
        show_sections(self.proposals, sections or [('', idle)])

    def submit(self, _event=None):
        if self.session or self.closing:
            return 'break'
        instruction = self.input.get('1.0', 'end-1c').strip()
        if not 1 <= len(instruction) <= 4000 or '\0' in instruction:
            self.status.set('请输入 1 至 4000 字的指令')
            self.input.focus_set()
            return 'break'
        return self.start_session(['--require-approval', '--', instruction], '大脑正在解释指令')

    def decide(self, decision):
        if self.session or self.closing:
            return
        index = self.history.current()
        directory = self.history_records[index-1][0] if index > 0 else self.directory
        if directory:
            self.start_session(['--resume', directory.name, '--decision', decision], '正在登记审批决定')

    def start_session(self, arguments, status):
        try:
            self.session = MissionSession([*self.arguments, *arguments])
        except OSError as error:
            self.record = self.record_stamp = self.directory = None
            self.worker_error = failure_reason(error)
            self.status.set('任务进程启动失败')
            self.history.current(0)
            self.show_proposal()
            return 'break'
        self.directory = self.record = self.record_stamp = self.worker_error = None
        self.interrupting = False
        self.input.configure(state='disabled')
        self.send.configure(state='disabled')
        self.stop.configure(state='normal')
        self.status.set(status)
        show_sections(self.brain_text, [])
        self.history.current(0)
        self.show_proposal()
        self.set_frame(None)
        return 'break'

    def refresh_record(self, directory):
        stamp = (directory / 'state.json').stat().st_mtime_ns
        if self.record_stamp == (directory, stamp):
            return
        self.record = read_record(directory)
        self.record_stamp = (directory, stamp)
        spec, state = self.record
        status = STATUS.get(state['status'], state['status'])
        if state['status'] == 'ready' and not (state.get('recovered_objective') or spec.get('objective')):
            status = '解释失败，正在安全停止'
        self.status.set('正在中断任务' if self.interrupting else status)
        parts = [('任务目标', objective_text(spec, state))]
        if state.get('defects'):
            parts.append(('最近一次上报', defect_text(state['defects'][-1])))
        if state['status'] in ('blocked', 'brain_unavailable', 'planner_unavailable') or not spec.get('objective'):
            parts.extend(diagnostic_sections(spec, state)[:1])
        show_sections(self.brain_text, parts)
        if self.history.current() == 0:
            self.show_proposal()

    def poll(self):
        if self.session:
            directory, frame, error, code = self.session.snapshot()
            self.directory = directory
            if frame is not None and self.frame is not frame:
                self.set_frame(frame)
            if directory:
                try:
                    self.refresh_record(directory)
                except (OSError, ValueError, KeyError) as problem:
                    self.status.set(f'任务记录读取失败 · {problem}')
            if code is not None:
                if error or code not in (0, 2) or self.record is None:
                    self.worker_error = '操作员中断了任务。' if self.interrupting else error or f'任务进程以退出码 {code} 结束。'
                    self.status.set('任务已中断' if self.interrupting else '任务进程异常退出')
                elif self.record:
                    status = self.record[1]['status']
                    self.status.set(STATUS.get(status, status))
                self.session = None
                if self.closing:
                    self.root.destroy()
                    return
                if self.frame is not None and self.frame['phase'] != 'last':
                    self.set_frame(None)
                self.send.configure(state='normal')
                self.input.configure(state='normal')
                self.stop.configure(state='disabled')
                self.load_history()
        self.root.after(POLL_MS, self.poll)

    def interrupt(self):
        if self.session and not self.interrupting:
            self.interrupting = True
            self.status.set('正在中断任务')
            self.stop.configure(state='disabled')
            self.session.interrupt()

    def close(self):
        if self.session:
            self.closing = True
            self.interrupt()
        else:
            self.root.destroy()
