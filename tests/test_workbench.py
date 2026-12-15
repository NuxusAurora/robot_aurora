import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from apps.workbench.camera import HEIGHT, WIDTH, camera_viewer
from apps.workbench.records import objective_text, proposal_sections, read_record, reported_missions
from apps.workbench.session import MissionSession
from scripts.run_simulation import observed_actor
from simulation.mujoco_env import MujocoEnv


def wait_until(check, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(.02)
    raise AssertionError('workbench timed out')


class WorkbenchRecordsTests(unittest.TestCase):
    def test_direct_and_historical_proposals_preserve_their_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp)
            folder = registry/'missions'/'old-task'
            folder.mkdir(parents=True)
            spec = {'instruction': '抬手', 'objective': {'kind': 'unmodeled'}}
            state = {'status': 'capability_pending', 'defects': [{'reasons': ['缺少抬手技能']}],
                     'capability_proposal': {'needed_capability': '抬手', 'candidate_change': '训练上肢',
                                             'measured_outcome': '测量抬手高度'}}
            for filename, record in [('request', spec), ('state', state)]:
                (folder/f'{filename}.json').write_text(json.dumps(record))
            self.assertEqual(reported_missions(registry), [(folder, '抬手')])
            sections = dict(proposal_sections(*read_record(folder)))
            self.assertEqual(sections['开发提案'], '训练上肢')
            self.assertEqual(sections['验收目标'], '测量抬手高度')
            self.assertEqual(proposal_sections(spec, {}), [])
            recovered = {'recovered_objective': {'kind': 'turn_then_walk', 'turn_degrees': -90, 'steps': 3}}
            self.assertIn('右转 90°', objective_text(spec, recovered))

    def test_observer_reports_only_successful_inferences_and_returns_original_correction(self):
        actor, viewer = Mock(), Mock()
        observed = observed_actor(actor, viewer, 'step_left')
        self.assertIs(observed.predict(1), actor.predict.return_value)
        actor.predict.side_effect = ValueError('failed inference')
        with self.assertRaises(ValueError):
            observed.predict(2)
        viewer.on_inference.assert_called_once_with('step_left')
        self.assertIs(observed_actor(actor, None, 'stand'), actor)

    def test_graphics_outage_is_visible_and_does_not_fail_a_motor_task(self):
        from apps.runtime.tasks import execute_goal
        from core.interfaces.brain import Goal
        from core.memory.registry import Registry
        frames = []
        with tempfile.TemporaryDirectory() as tmp, patch('mujoco.Renderer', side_effect=RuntimeError('camera offline')):
            root = Path(tmp)
            directory = execute_goal(Goal(goal='hold', skill='stop', max_duration=.04),
                                     Registry(root/'registry'), root/'episodes',
                                     viewer=lambda env: camera_viewer(env, frames.append))
            self.assertEqual(json.loads((directory/'run.json').read_bytes())['status'], 'completed')
        self.assertIsNone(frames[-1]['rgb'])
        self.assertEqual((frames[-1]['camera_error'], frames[-1]['step']), ('camera offline', 20))
        renderer = Mock()
        renderer.render.side_effect = RuntimeError('frame unavailable')
        renderer.close.side_effect = RuntimeError('graphics context lost')
        with patch('mujoco.Renderer', return_value=renderer), self.assertLogs('apps.workbench.camera', 'WARNING'):
            with camera_viewer(MujocoEnv('camera-outage'), frames.append) as view:
                view.sync()
        self.assertEqual(frames[-1]['camera_error'], 'frame unavailable')


@unittest.skipUnless(os.environ.get('DISPLAY') or os.environ.get('MUJOCO_GL') in ('egl', 'osmesa'),
                     'needs a MuJoCo rendering backend')
class WorkbenchRuntimeTests(unittest.TestCase):
    def test_camera_reads_guarded_state_without_changing_it(self):
        env = MujocoEnv('workbench-camera-test')
        qpos, ctrl = env.data.qpos.copy(), env.data.ctrl.copy()
        frames = []
        with camera_viewer(env, frames.append) as view:
            view.sync()
            np.testing.assert_array_equal(env.data.qpos, qpos)
            np.testing.assert_array_equal(env.data.ctrl, ctrl)
            for _ in range(20):
                env.step()
        last = frames[-1]
        self.assertEqual((last['phase'], last['step'], last['inferences']), ('last', 20, 0))
        self.assertEqual(last['control'], env.control_status())
        self.assertEqual(len(last['rgb']), WIDTH*HEIGHT*3)
        self.assertNotEqual(frames[0]['rgb'], last['rgb'])

    def test_jump_camera_shows_takeoff_and_preserves_trial_results(self):
        from simulation.jump import JumpActor, trial

        archive = Path(__file__).resolve().parents[1]/'artifacts/reports/jump-resume-20261205T1128Z'
        model = json.loads((archive/'original-replay.json').read_bytes())['model']
        actor = JumpActor.load(archive/'candidate-3'/'actor.npy', model)
        headless = trial(actor, 73109)
        airborne = []

        def observe(frame):
            if frame['phase'] == 'live' and not any(frame['feet'].values()):
                airborne.append(frame)

        started = time.monotonic()
        live = trial(actor, 73109, viewer=lambda env: camera_viewer(env, observe))
        self.assertGreaterEqual(time.monotonic() - started, 4.45)
        self.assertEqual(live, headless)
        self.assertGreater(live['flight_ticks'], 0)
        self.assertTrue(any(frame['control']['action'] == 'jump_in_place' and frame['rgb'] for frame in airborne))

    def run_hold(self, tmp, duration):
        root = Path(tmp)
        objective = root/'goal.json'
        objective.write_text(json.dumps({'instruction': '保持停止', 'kind': 'stop', 'duration_s': duration}))
        session = MissionSession(['--objective', str(objective), '--planner', 'local', '--max-rounds', '0',
                                  '--registry', str(root/'registry'), '--output-root', str(root/'episodes')])
        self.addCleanup(session.interrupt)
        return session

    def test_real_frames_and_last_step_match_persisted_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.run_hold(tmp, .8)
            observed = {}

            def completed():
                directory, frame, error, code = session.snapshot()
                self.assertIsNone(error)
                if frame:
                    observed[frame['step']] = hashlib.sha256(frame['rgb']).digest()
                return (directory, frame, code) if code is not None else None

            directory, frame, code = wait_until(completed)
            self.assertEqual((code, read_record(directory)[1]['status']), (0, 'completed'))
            episode = json.loads(next((Path(tmp)/'episodes').glob('*/run.json')).read_bytes())
            self.assertEqual((frame['step'], frame['control']), (episode['steps_completed'], episode['control']))
            self.assertEqual(frame['phase'], 'last')
            self.assertGreater(len(set(observed.values())), 1)

    def test_interrupt_is_acknowledged_by_guarded_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = self.run_hold(tmp, 10.)
            wait_until(lambda: (session.snapshot()[1] or {}).get('step', 0) > 0)
            session.interrupt()
            wait_until(lambda: session.snapshot()[3] is not None)
            directory, frame, _, code = session.snapshot()
            self.assertEqual((code, read_record(directory)[1]['status']), (2, 'interrupted'))
            self.assertFalse(frame['control']['actuation_enabled'])
            self.assertEqual(frame['control']['action'], 'emergency_stop')

    def test_footstep_view_reports_the_actual_network_and_final_halt(self):
        from core.locomotion.footsteps import FootActor, SIDES
        from simulation.walking import walk
        pair = Path(__file__).resolve().parents[1]/'evolution/candidates/nb11-development-d'
        actors = {side: FootActor.load(pair/f'{side}.pt', side, .08) for side in SIDES}
        actors['right'] = Mock(wraps=actors['right'])
        observed = {}

        def remember(frame):
            observed.update(frame)

        row = walk(actors, 1, 'right', .08, viewer=lambda env: camera_viewer(env, remember),
                   requests=lambda step: 'emergency_stop' if step >= 560 else None)
        self.assertTrue(row['interrupted'])
        self.assertEqual((observed['last_policy'], observed['step']), ('step_right', 560))
        self.assertGreater(actors['right'].predict.call_count, 0)
        self.assertEqual(observed['inferences'], actors['right'].predict.call_count)
        self.assertFalse(observed['control']['actuation_enabled'])


@unittest.skipUnless(os.environ.get('DISPLAY'), 'needs a desktop display')
class WorkbenchDesktopTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux') and Path('/usr/share/X11/locale/locale.dir').is_file(),
                         'needs the system X11 locale tables')
    def test_startup_opens_x_input_method_and_respects_custom_locale_directory(self):
        # Xlib caches the locale when the first display opens. Use a fresh process for each launch.
        probe = """import os
from apps.workbench.desktop import create_root
root = create_root()
root.withdraw()
print(os.environ['XLOCALEDIR'], root.tk.call('tk', 'useinputmethods'), sep='\\n')
root.destroy()
"""
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / 'locale'
            custom.symlink_to('/usr/share/X11/locale', target_is_directory=True)
            for selected in (None, str(custom)):
                with self.subTest(selected=selected):
                    env = dict(os.environ, XMODIFIERS='@im=none', LC_ALL='C.UTF-8')
                    env.pop('XLOCALEDIR', None)
                    if selected:
                        env['XLOCALEDIR'] = selected
                    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True,
                                            cwd=Path(__file__).resolve().parents[1], env=env, check=True, timeout=15)
                    self.assertEqual(result.stdout.splitlines(), [selected or '/usr/share/X11/locale', '1'])

    def test_control_wheel_resizes_only_the_hovered_panel_and_preserves_editing(self):
        from tkinter import TkVersion, font
        from apps.workbench.desktop import Workbench, create_root, show_sections
        with tempfile.TemporaryDirectory() as tmp, patch.object(Workbench, 'load_initial'):
            root = create_root()
            self.addCleanup(root.destroy)
            app = Workbench(root, Path(tmp), [])
            app.input.insert('1.0', '向前走三步')
            app.input.mark_set('insert', '1.2')
            show_sections(app.proposals, [('验收', '测量记录\n' * 150)])
            root.update()

            def size(widget, heading=False):
                name = widget.tag_cget('heading', 'font') if heading else widget.cget('font')
                return -font.nametofont(str(name), root).cget('size')

            left = size(app.input)
            right = size(app.proposals)
            heading = size(app.proposals, heading=True)
            app.send.event_generate('<Control-MouseWheel>', delta=120)
            self.assertEqual((size(app.input), size(app.proposals)), (left + 2, right))
            if TkVersion < 8.7 and root.tk.call('tk', 'windowingsystem') == 'x11':
                app.history.event_generate('<Control-Button-5>')
            else:
                app.history.event_generate('<Control-MouseWheel>', delta=-120)
            self.assertEqual((size(app.input), size(app.proposals), size(app.proposals, heading=True)),
                             (left + 2, right - 2, heading - 2))
            self.assertEqual(app.history.current(), 0)
            self.assertEqual(app.input.get('1.0', 'end-1c'), '向前走三步')
            self.assertEqual(app.input.index('insert'), '1.2')
            self.assertIsNone(app.session)

            for _ in range(20):
                app.proposals.event_generate('<Control-MouseWheel>', delta=120)
            root.update()
            self.assertEqual(size(app.proposals), right + 16)
            self.assertEqual(app.proposals.yview()[0], 0)
            app.proposals.event_generate('<MouseWheel>', delta=-120)
            root.update()
            self.assertGreater(app.proposals.yview()[0], 0)
            self.assertEqual(size(app.proposals), right + 16)
            for _ in range(20):
                app.proposals.event_generate('<Control-MouseWheel>', delta=-120)
            self.assertEqual(size(app.proposals), right - 4)

    def test_large_side_fonts_keep_the_interrupt_button_visible_in_a_narrow_window(self):
        from tkinter import font
        from apps.workbench.desktop import Workbench, create_root
        with tempfile.TemporaryDirectory() as tmp, patch.object(Workbench, 'load_initial'):
            root = create_root()
            self.addCleanup(root.destroy)
            app = Workbench(root, Path(tmp), [])
            app.record = ({'instruction': '向前走'}, {'status': 'awaiting_approval'})
            app.show_proposal()
            root.geometry('760x480')
            root.update()
            for _ in range(8):
                app.input.event_generate('<Control-MouseWheel>', delta=120)
                app.proposals.event_generate('<Control-MouseWheel>', delta=120)
            root.update()
            self.assertGreater(app.stop.winfo_y(), app.send.winfo_y())
            self.assertGreater(app.reject.winfo_y(), app.approve.winfo_y())
            self.assertTrue(app.brain_text.winfo_ismapped())
            body_font = font.nametofont(str(app.brain_text.cget('font')), root)
            self.assertGreaterEqual(app.brain_text.winfo_height(), body_font.metrics('linespace'))
            self.assertTrue(app.proposals.winfo_ismapped())
            for control in (app.send, app.stop, app.approve, app.reject):
                self.assertTrue(control.winfo_ismapped())
                self.assertLessEqual(control.winfo_x() + control.winfo_width(), control.master.winfo_width())
                self.assertLessEqual(control.winfo_y() + control.winfo_height(), control.master.winfo_height())
            root.geometry('1320x740')
            root.update()
            self.assertEqual(app.stop.winfo_y(), app.send.winfo_y())
            self.assertEqual(app.reject.winfo_y(), app.approve.winfo_y())

    def test_evolver_service_failure_is_readable_in_live_and_reopened_history(self):
        import tkinter as tk
        from apps.workbench.desktop import Workbench
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            fake = path/'provider'
            fake.write_text("""#!/usr/bin/env python3
import json, pathlib, sys
sys.stdin.read()
schema = json.loads(pathlib.Path(sys.argv[sys.argv.index('--output-schema')+1]).read_bytes())
if schema['title'] == 'Objective':
    record = dict(instruction='抬手', kind='unmodeled', unmet='缺少抬手动作')
    pathlib.Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(json.dumps(record))
else:
    print(json.dumps(dict(type='error', message='HTTP 429 private-test-detail')))
    sys.exit(17)
""")
            fake.chmod(0o700)
            config = path/'brain.json'
            config.write_text(json.dumps(dict(backend='codex', executable=str(fake), model='test',
                                              budget_path=str(path/'calls.sqlite3'))))
            registry = path/'memory'
            args = ['--registry', str(registry), '--brain-config', str(config), '--output-root', str(path/'episodes')]
            root = tk.Tk()
            self.addCleanup(root.destroy)
            app = Workbench(root, registry, args)
            app.input.insert('1.0', '抬手')
            app.submit()
            wait_until(lambda: (root.update() or app.session is None))
            for selection in (0, 1):
                app.history.current(selection)
                app.show_proposal()
                body = app.proposals.get('1.0', 'end')
                self.assertIn('生成能力提案失败', body)
                self.assertIn('HTTP 429', body)
                self.assertIn('退出码 17', body)
                self.assertNotIn('private-test-detail', body)
                self.assertNotIn('等待大脑', body)
            app.load_history()
            self.assertEqual(app.history.current(), 1)
            self.assertNotIn('private-test-detail', (app.directory/'state.json').read_text())

    def test_canvas_keeps_the_final_picture_and_uses_standby_on_camera_failure(self):
        from apps.workbench.desktop import Workbench, create_root
        with tempfile.TemporaryDirectory() as tmp, patch('mujoco.Renderer', side_effect=RuntimeError('offline')):
            root = create_root()
            self.addCleanup(root.destroy)
            app = Workbench(root, Path(tmp), [])
            root.update()
            def center():
                root.update_idletasks()
                return app.photo.get(app.photo.width() // 2, app.photo.height() // 2)

            standby = center()
            frames = []
            with camera_viewer(MujocoEnv('offline'), frames.append):
                pass
            app.session = Mock()
            app.set_frame(frames[-1])
            self.assertEqual(center(), standby)
            self.assertIn('相机不可用', app.caption.get())
            live = dict(frames[-1], phase='live', camera_error=None, rgb=bytes([255, 0, 0]) * (WIDTH * HEIGHT))
            app.set_frame(live)
            self.assertEqual(center(), (255, 0, 0))
            last = dict(live, phase='last', seconds=4.5)
            app.session.snapshot.return_value = (None, last, None, 0)
            app.record = ({}, {'status': 'completed'})
            app.poll()
            self.assertIsNone(app.session)
            self.assertEqual(center(), (255, 0, 0))
            self.assertIn('本次末帧', app.caption.get())
            self.assertEqual(app.status.get(), '任务已完成')
            with patch('apps.workbench.desktop.MissionSession'):
                app.start_session([], '大脑正在解释指令')
            self.assertEqual(center(), standby)
            self.assertEqual(app.caption.get(), 'G1 · 默认站姿')

    def test_submit_report_fullscreen_restore_and_reopen_history(self):
        import tkinter as tk
        from apps.workbench.desktop import Workbench
        with tempfile.TemporaryDirectory() as tmp:
            rootdir = Path(tmp)
            fake = rootdir/'test-brain'
            fake.write_text("""#!/usr/bin/env python3
import json, pathlib, sys
sys.stdin.read()
pathlib.Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(json.dumps(
    dict(instruction='抬手转一转',kind='unmodeled',unmet='尚无上肢旋转技能')))
""")
            fake.chmod(0o700)
            config = rootdir/'brain.json'
            config.write_text(json.dumps(dict(backend='codex', executable=str(fake), model='test-interpreter',
                                              budget_path=str(rootdir/'calls.sqlite3'))))
            registry = rootdir/'memory'
            args = ['--registry', str(registry), '--brain-config', str(config), '--planner', 'local',
                    '--output-root', str(rootdir/'episodes')]
            root = tk.Tk()
            self.addCleanup(root.destroy)
            app = Workbench(root, registry, args)
            root.update()
            idle_pixel = app.photo.get(app.photo.width() // 2, app.photo.height() // 2)
            self.assertGreater(max(idle_pixel), 20)
            self.assertEqual(app.caption.get(), 'G1 · 默认站姿')
            self.assertLess(app.brain.winfo_rootx(), app.canvas.winfo_rootx())
            self.assertLess(app.canvas.winfo_rootx(), app.evolver.winfo_rootx())
            original = app.canvas.winfo_width()
            app.expand.invoke()
            wait_until(lambda: (root.update() or app.canvas.winfo_width()) > original)
            self.assertFalse(app.brain.winfo_ismapped())
            app.expand.focus_force()
            root.update()
            app.expand.event_generate('<Escape>')
            wait_until(lambda: (root.update() or app.canvas.winfo_width()) == original)
            self.assertEqual(app.expand['text'], '全屏')
            self.assertTrue(app.evolver.winfo_ismapped())
            app.send.invoke()
            self.assertIsNone(app.session)
            app.input.insert('1.0', '抬手转一转')
            app.send.invoke()
            root.update_idletasks()
            self.assertEqual(app.photo.get(app.photo.width() // 2, app.photo.height() // 2), idle_pixel)
            running = app.session
            app.submit()
            self.assertIs(running, app.session)
            wait_until(lambda: (root.update() or app.session is None))
            self.assertEqual(app.status.get(), '能力待开发')
            self.assertIsNone(app.frame)
            root.update_idletasks()
            self.assertEqual(app.caption.get(), 'G1 · 默认站姿')
            self.assertEqual(app.canvas.itemcget(app.empty_message, 'state'), 'hidden')
            self.assertEqual(app.photo.get(app.photo.width() // 2, app.photo.height() // 2), idle_pixel)
            self.assertIn('尚无上肢旋转技能', app.proposals.get('1.0', 'end'))
            self.assertIn('验收目标', app.proposals.get('1.0', 'end'))
            saved = app.directory
            self.assertEqual(app.history_records[0][0], saved)
            # A new workbench reads the record from disk without starting another mission.
            other = tk.Toplevel(root)
            reopened = Workbench(other, registry, args)
            reopened.history.current(1)
            reopened.show_proposal()
            self.assertIn('抬手转一转', reopened.proposals.get('1.0', 'end'))
            self.assertIsNone(reopened.session)
