"""Own one local mission process and its latest camera frame."""
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]


class MissionSession:
    def __init__(self, arguments):
        self._lock = threading.Lock()
        self._directory = self._frame = self._error = self._exit_code = None
        receiver, sender = multiprocessing.Pipe(duplex=False)
        try:
            self.process = subprocess.Popen(
                [sys.executable, '-m', 'apps.workbench.worker', str(sender.fileno()), *arguments],
                cwd=ROOT, pass_fds=(sender.fileno(),), stdin=subprocess.PIPE, start_new_session=True)
        except BaseException:
            receiver.close()
            raise
        finally:
            sender.close()
        threading.Thread(target=self._receive, args=(receiver,), daemon=True).start()

    def _receive(self, receiver):
        # Drain independently of drawing/resizing. At most one RGB frame is retained.
        try:
            with receiver:
                while True:
                    kind, value = receiver.recv()
                    with self._lock:
                        if kind == 'mission':
                            self._directory = Path(value)
                        elif kind == 'frame':
                            self._frame = value
                        elif kind == 'error':
                            self._error = value
        except (EOFError, OSError):
            pass
        finally:
            code = self.process.wait()
            self.process.stdin.close()
            with self._lock:
                self._exit_code = code

    def snapshot(self):
        with self._lock:
            return self._directory, self._frame, self._error, self._exit_code

    def interrupt(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
