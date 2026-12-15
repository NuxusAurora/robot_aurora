"""Exercise the desktop with the configured Brain and save a window capture and mission evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apps.workbench.desktop import Workbench, create_root

TURN = '向左转半圈，然后前进一步。'


def exercise(app, instruction, temp):
    app.input.delete('1.0', 'end')
    app.input.insert('1.0', instruction)
    app.send.invoke()
    images = {}
    policies = set()
    expanded = restored = False
    deadline = time.monotonic() + 300
    capture = temp / 'window.xwd'
    while app.session is not None:
        if time.monotonic() > deadline:
            raise TimeoutError('workbench acceptance timed out')
        app.root.update()
        if instruction == '请原地站立两秒' and app.history_records and app.history.current() == 0 and app.session:
            app.history.current(1)
            app.show_proposal()
        frame = app.frame
        if frame and frame['rgb']:
            images[frame['step']] = hashlib.sha256(frame['rgb']).hexdigest()
            if frame['last_policy']:
                policies.add(frame['last_policy'])
            if instruction == TURN and frame['seconds'] >= .5 and not expanded:
                app.expand.invoke()
                expanded = app.fullscreen
            if expanded and not restored and frame['seconds'] >= 2:
                app.expand.focus_force()
                app.expand.event_generate('<Escape>')
                restored = not app.fullscreen
            if frame['phase'] == 'live' and frame['inferences'] >= 10 and not capture.exists():
                app.root.update_idletasks()
                subprocess.run(['xwd', '-silent', '-id', str(app.root.winfo_id()), '-out', str(capture)],
                               check=True, timeout=5)
        time.sleep(.015)
    spec, state = app.record
    assert spec['source'] == 'CodexBrainService' and not spec['brain_error']
    case = dict(instruction=instruction, mission=app.directory.name, source=spec['source'],
                brain_model=spec['brain_model'], planner=spec['planner'], objective=spec['objective'],
                status=state['status'], attempts=len(state['attempts']), training_rounds=len(state['rounds']),
                capability_proposal=state.get('capability_proposal'), distinct_images=len(set(images.values())),
                displayed_first_step=min(images, default=None), displayed_last_step=max(images, default=None),
                observed_policies=sorted(policies), gui_status=app.status.get())
    if instruction == '抬手转一转':
        assert state['status'] == 'capability_pending' and not state['rounds'] and not images
        assert state['capability_proposal']['candidate_change'] in app.proposals.get('1.0', 'end')
        assert not (temp/'episodes').exists()
    elif instruction == TURN:
        attempt = json.loads(Path(state['attempts'][-1]['evidence']).read_bytes())
        motion = attempt['measurements']
        case.update(turned_degrees=motion['turn']['handoff']['signed_degrees'],
                    landing_lead_m=motion['phases'][0]['flights'][0]['lead_m'],
                    fixed_double_support_steps=motion['double_support_ticks'], physics_steps=motion['completed_ticks'],
                    inferences=frame['inferences'], fullscreen_restored=restored)
        assert state['status'] == 'completed' and attempt['outcome'] == 'passed' and not state['rounds']
        assert {'step_right', 'pivot'} <= policies and frame['step'] == motion['completed_ticks'] and restored
    else:
        run = json.loads(next((temp/'episodes').glob('*/run.json')).read_bytes())
        case.update(episode=run['episode_id'], last_policy=frame['last_policy'], inferences=frame['inferences'],
                    episode_inferences=run['actor']['inference_calls'], physics_steps=run['steps_completed'],
                    displayed_last_step=frame['step'], final_control=frame['control'],
                    standing_actor_sha256=run['actor']['sha256'])
        assert state['status'] == 'completed' and frame['phase'] == 'last' and case['distinct_images'] > 1
        assert case['episode_inferences'] == case['inferences'] > 0 and frame['step'] == run['steps_completed']
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new audit directory')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new audit directory')
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        registry = temp/'memory'
        registry.mkdir()
        memory = ROOT/'data/memory'
        with sqlite3.connect((memory/'registry.sqlite3').as_uri()+'?mode=ro', uri=True) as src, \
                sqlite3.connect(registry/'registry.sqlite3') as dest:
            src.backup(dest)
            model = src.execute('SELECT model_id FROM active WHERE slot=1').fetchone()[0]
        shutil.copytree(memory/'models'/model, registry/'models'/model)
        turn = registry/'turn_walk'
        turn.mkdir()
        with sqlite3.connect((memory/'turn_walk/registry.sqlite3').as_uri()+'?mode=ro', uri=True) as src, \
                sqlite3.connect(turn/'registry.sqlite3') as dest:
            src.backup(dest)
        shutil.copytree(memory/'turn_walk/footsteps', turn/'footsteps')
        root = create_root()
        app = Workbench(root, registry, ['--registry', str(registry), '--output-root', str(temp/'episodes'),
                                      '--brain-config', str(ROOT/'configs/brain.json')])
        root.update()
        try:
            cases = [exercise(app, '抬手转一转', temp)]
            app.arguments.extend(['--max-rounds', '0'])
            cases.extend(exercise(app, command, temp) for command in ('请原地站立两秒', TURN))
        finally:
            if app.session:
                app.interrupt()
                while app.session:
                    root.update()
                    time.sleep(.03)
            root.destroy()
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', str(temp/'window.xwd'),
                        '-frames:v', '1', str(temp/'workbench.png')], check=True)
        stamp = datetime.now(timezone.utc).isoformat()
        audit = dict(verified_utc=stamp, registry='isolated copies of accepted standing and turn/walk releases',
                     active_standing_model=model, cases=cases)
        args.output.mkdir(parents=True)
        (args.output/'acceptance.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
        shutil.copyfile(temp/'workbench.png', args.output/'workbench.png')


if __name__ == '__main__':
    main()
