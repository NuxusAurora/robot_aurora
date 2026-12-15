"""Run the standard robot CLI in the workbench's private mission process."""
from multiprocessing.connection import Connection
import os
import signal
import sys
import threading


def main():
    fd = int(sys.argv[1])
    os.set_inheritable(fd, False)
    channel = Connection(fd, readable=False)

    def watch_parent():
        # The GUI holds the pipe open for the lifetime of the mission.
        if not os.read(sys.stdin.fileno(), 1):
            if os.getpgrp() == os.getpid():
                os.killpg(os.getpid(), signal.SIGINT)
            else:
                signal.raise_signal(signal.SIGINT)

    threading.Thread(target=watch_parent, daemon=True).start()
    with channel:
        try:
            # The workbench camera is offscreen and does not need an X11 OpenGL context.
            if sys.platform.startswith('linux') and 'PYOPENGL_PLATFORM' not in os.environ:
                os.environ.setdefault('MUJOCO_GL', 'egl')
            from apps.workbench.camera import camera_viewer
            from scripts.run_robot import main as run_robot

            return run_robot(sys.argv[2:],
                             viewer_factory=lambda env: camera_viewer(env, lambda frame: channel.send(('frame', frame))),
                             mission_started=lambda journal: channel.send(('mission', str(journal.directory))))
        except KeyboardInterrupt:
            return 130
        except (BrokenPipeError, ConnectionResetError):
            return 1
        except Exception as error:
            from apps.runtime.diagnostics import failure_reason
            channel.send(('error', failure_reason(error)))
            return 1


if __name__ == '__main__':
    sys.exit(main())
