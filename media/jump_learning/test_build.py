"""Independent checks on the archived trials, edit clock, and decoded workbench movie."""
import hashlib
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np

from media.jump_learning.build import FPS, ROOT, STAGES, WINDOW, timeline, verify_row
from simulation.jump import JumpActor, trial

HERE = Path(__file__).resolve().parent


class WorkbenchFilmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads((HERE / "replay.json").read_bytes())
        cls.movie = HERE / cls.audit["file"]

    def test_sources_replay_at_archived_seeds(self):
        self.assertEqual([s.name for s in STAGES], [s["stage"] for s in self.audit["stages"]])
        for stage, entry in zip(STAGES, self.audit["stages"], strict=True):
            with self.subTest(stage=stage.name):
                decision, expected = stage.sources()
                actor = JumpActor.load(ROOT / entry["actor"], decision["model"])
                verify_row(trial(actor, stage.seed), expected)
                verify_row(entry["replay"], expected)

    def test_steps_are_monotonic_and_the_flight_peaks_survive_sampling(self):
        for stage, entry in zip(STAGES, self.audit["stages"], strict=True):
            steps = list(timeline(stage.spans))
            self.assertTrue(all(a < b for a, b in zip(steps, steps[1:])))
            self.assertEqual(len(steps), entry["unique_camera_images"])
            self.assertEqual(len(steps), entry["frames"])
        for stage, peak in zip(STAGES[1:], (714, 755, 755), strict=True):
            self.assertIn(peak, timeline(stage.spans))
        final = timeline(STAGES[-1].spans)
        self.assertEqual(max(final), 2250)
        self.assertEqual([final[k] for k in final if k >= 1250], [1] * (2 * FPS + 1))
        with self.assertRaises(ValueError):
            timeline(((0, 50, 2), (51, 100, 2)))

    def test_encoded_video_and_chapters(self):
        self.assertEqual(hashlib.sha256(self.movie.read_bytes()).hexdigest(), self.audit["sha256"])
        result = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_streams",
            "-show_chapters", "-of", "json", str(self.movie)
        ]))
        stream, = result["streams"]
        self.assertEqual((stream["width"], stream["height"]), WINDOW)
        self.assertEqual((stream["codec_name"], stream["pix_fmt"], stream["avg_frame_rate"]),
                         ("h264", "yuv420p", f"{FPS}/1"))
        count = 0
        for chapter, entry in zip(result["chapters"], self.audit["stages"], strict=True):
            self.assertEqual(chapter["tags"]["title"], entry["stage"])
            self.assertAlmostEqual(float(chapter["start_time"]), count / FPS, places=3)
            count += entry["frames"]
            self.assertAlmostEqual(float(chapter["end_time"]), count / FPS, places=3)
        self.assertEqual(int(stream["nb_read_frames"]), count)

    def test_middle_motion_is_in_the_decoded_robot_view(self):
        # This fixed region contains the G1. All text, contact readings and clocks lie outside it.
        width, height = 360, 430
        crop = f"crop={width}:{height}:620:223,extractplanes=y"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(self.movie), "-map", "0:v:0",
                   "-vf", crop, "-pix_fmt", "gray", "-f", "rawvideo", "-"]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
            for index, entry in enumerate(self.audit["stages"]):
                previous = None
                for _ in range(entry["frames"]):
                    image = decoder.stdout.read(width * height)
                    self.assertEqual(len(image), width * height)
                    if index in (1, 2):
                        current = np.frombuffer(image, dtype=np.uint8).astype(np.int16)
                        if previous is not None:
                            self.assertGreater(np.count_nonzero(np.abs(current - previous) >= 5), 50)
                        previous = current
            self.assertEqual(decoder.stdout.read(1), b"")
            self.assertEqual(decoder.wait(), 0)


if __name__ == "__main__":
    unittest.main()
