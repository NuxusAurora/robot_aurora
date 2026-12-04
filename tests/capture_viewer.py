"""Run the native viewer on X11 and capture only the simulation's mapped window."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_window(process):
    deadline = time.monotonic() + 15
    while process.poll() is None and time.monotonic() < deadline:
        result = subprocess.run(["xdotool", "search", "--onlyvisible", "--pid", str(process.pid)],
                                capture_output=True, text=True)
        for xid in result.stdout.split():
            props = subprocess.check_output(["xprop", "-id", xid, "_NET_WM_PID", "WM_NAME", "WM_CLASS"], text=True)
            info = subprocess.check_output(["xwininfo", "-id", xid], text=True)
            if (f"_NET_WM_PID(CARDINAL) = {process.pid}\n" in props and "mujoco" in props.lower()
                    and "Map State: IsViewable" in info):
                return xid, props, info
        time.sleep(0.1)
    raise RuntimeError("the simulation did not expose a viewable MuJoCo X11 window")


def main():
    cmd = [sys.executable, str(ROOT / "scripts/run_simulation.py"),
           "--viewer", "--steps", "4000", "--log-every", "10"]
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        try:
            first = proc.stdout.readline().strip()
            print(first, flush=True)
            if not first.startswith("Episode directory: "):
                raise RuntimeError("simulation did not announce its log directory")
            directory = Path(first.removeprefix("Episode directory: "))
            xid, props, info = find_window(proc)
            time.sleep(0.8)  # allow the real window to present several frames
            captured = datetime.now(timezone.utc).isoformat()
            image_path = directory / "viewer.png"
            with tempfile.TemporaryDirectory() as td:
                xwd = str(Path(td) / "window.xwd")
                subprocess.run(["xwd", "-silent", "-id", xid, "-out", xwd], check=True)
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", xwd,
                                "-frames:v", "1", str(image_path)], check=True)
            image = image_path.read_bytes()
            width, height = struct.unpack(">II", image[16:24])
            if image[:8] != b"\x89PNG\r\n\x1a\n" or min(width, height) < 200:
                raise RuntimeError("invalid window capture")
            record = {"episode_id": directory.name, "captured_utc": captured, "display": os.environ["DISPLAY"],
                      "pid": proc.pid, "window_id": xid, "xprop": props, "xwininfo": info,
                      "pixels": [width, height], "png_sha256": hashlib.sha256(image).hexdigest()}
            print(f"Mapped native window {xid}, captured {width}x{height}", flush=True)
            output, _ = proc.communicate(timeout=20)
            print(output, end="")
            record["process_exit_code"] = proc.returncode
            (directory / "viewer-window.json").write_text(json.dumps(record, indent=2) + "\n")
            if proc.returncode:
                raise RuntimeError(f"viewer process exited {proc.returncode}")
            run = json.loads((directory / "run.json").read_text())
            if run["status"] != "completed" or run["viewer_syncs"] < 2:
                raise RuntimeError("viewer episode did not finish")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
