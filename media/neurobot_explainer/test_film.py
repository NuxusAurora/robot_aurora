"""Independent checks for the script, picture sources and delivered silent film."""

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops

from build import SCRIPT, SRT, VIDEO
from edit import FPS, HERE, make_edit, manuscript, read_story, subtitles
from film import CLIP, ROOT, SCENES, SIZE, Evidence, frame_image


class EditingTests(unittest.TestCase):
    def setUp(self):
        self.story = read_story()
        self.edit = make_edit(self.story)

    def test_every_word_is_in_a_nonoverlapping_subtitle(self):
        previous = 0
        for source, scene in zip(self.story, self.edit["scenes"], strict=True):
            self.assertEqual("".join(c["text"] for c in scene["cues"]), "".join(source["lines"]))
            self.assertEqual(len(scene["beats"]), len(source["lines"]))
            for cue in scene["cues"]:
                self.assertGreaterEqual(cue["first"], previous)
                self.assertLess(cue["first"], cue["end"])
                self.assertLessEqual(len(cue["text"]), 30)
                previous = cue["end"]
            self.assertLessEqual(previous, scene["frame"] + scene["frames"])

    def test_scenes_are_contiguous_and_all_have_a_painter(self):
        end = 0
        for scene in self.edit["scenes"]:
            self.assertEqual(scene["frame"], end)
            end += scene["frames"]
        self.assertEqual(end, self.edit["frames"])
        self.assertEqual(set(SCENES), {s["id"] for s in self.story})

    def test_delivered_text_matches_the_edit(self):
        self.assertEqual((HERE / SCRIPT).read_text(), manuscript(self.story, self.edit))
        self.assertEqual((HERE / SRT).read_text(), subtitles(self.edit))


class PictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Evidence()

    def test_ten_footfalls_exclude_brief_contact_breaks(self):
        accepted = self.data.missions["live-brain"]["attempts"][-1]
        self.assertEqual([s for s, _, _ in self.data.landings], accepted["sides"])
        self.assertEqual([v for _, v, _ in self.data.landings], accepted["lead_m"])
        for (_, _, tick), phase in zip(self.data.landings, self.data.ten["phases"], strict=True):
            (flight,) = [f for f in phase["flights"] if f["land_tick"] == tick]
            self.assertGreaterEqual(flight["clear_ticks"], 50)
            self.assertGreaterEqual(flight["airborne_dx_m"], 0.04)
            self.assertEqual(phase["support_loss_ticks"], 0)
        self.assertEqual(len(self.data.landings), 10)
        self.assertAlmostEqual(self.data.ten["pelvis_dx_m"], 0.766, places=3)
        self.assertEqual(self.data.ten["double_support_ticks"], 1000)

    def test_measurements_agree_with_spoken_numbers(self):
        self.assertEqual(
            (self.data.pushes["actor"], self.data.pushes["zero"], self.data.push_trials), (25, 20, 25)
        )
        pre, post = self.data.seven["attempts"]
        self.assertEqual([round(v * 100, 2) for v in pre["lead_m"]], [8.07, 7.99, 8.01])
        self.assertEqual([round(v * 100, 2) for v in post["lead_m"]], [7.08, 6.99, 7.05])
        self.assertEqual(self.data.seven["rounds"][0]["passed_cases"], 12)
        self.assertAlmostEqual(self.data.heading[-1][1], self.data.handoff["signed_degrees"], places=6)
        self.assertEqual(round(self.data.heading[-1][1], 2), 180.10)
        lead = self.data.turn["phases"][0]["flights"][0]["lead_m"]
        self.assertEqual(round(100 * lead, 2), 8.06)
        self.assertEqual(
            [x["accepted"] for x in self.data.missions["uneven-resumed"]["rounds"]],
            [False, False, False],
        )

    def test_live_footage_source(self):
        self.assertEqual(self.data.step["mp4_sha256"], hashlib.sha256(CLIP.read_bytes()).hexdigest())
        self.assertEqual(self.data.step["fps"], FPS)
        self.assertEqual(self.data.step["steps"], self.data.step["frames"] * 20)
        self.assertEqual(self.data.step["left_ungrounded_ticks"], 0)

    def test_footprints_change_as_landings_arrive(self):
        cut = make_edit(read_story())
        scene = next(s for s in cut["scenes"] if s["id"] == "ten")
        region = (60, 300, 1800, 610)
        first = frame_image(scene, 0, cut, HERE, self.data).crop(region)
        last = frame_image(scene, scene["frames"] - 1, cut, HERE, self.data).crop(region)
        self.assertIsNotNone(ImageChops.difference(first, last).getbbox())


class ModelViewTests(unittest.TestCase):
    def test_camera_moves_around_a_transparent_g1_keyframe(self):
        with TemporaryDirectory() as dest:
            subprocess.run(
                [ROOT / ".venv/bin/python", HERE / "model_views.py", dest, "--count", "2"], check=True
            )
            with Image.open(Path(dest) / "g1-000.png") as a, Image.open(Path(dest) / "g1-001.png") as b:
                self.assertEqual(a.mode, "RGBA")
                self.assertEqual(a.size, (680, 1000))
                self.assertEqual(a.getchannel("A").getextrema(), (0, 255))
                self.assertIsNotNone(
                    ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox()
                )


class DeliveryTests(unittest.TestCase):
    def test_mp4_picture_silence_and_chapters(self):
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_chapters",
                "-show_format",
                "-of",
                "json",
                HERE / VIDEO,
            ]
        )
        info = json.loads(probe)
        self.assertFalse(any(s["codec_type"] == "audio" for s in info["streams"]))
        (video,) = [s for s in info["streams"] if s["codec_type"] == "video"]
        self.assertEqual((video["width"], video["height"]), SIZE)
        self.assertEqual(
            (video["codec_name"], video["avg_frame_rate"], video["pix_fmt"]),
            ("h264", f"{FPS}/1", "yuv420p"),
        )
        cut = make_edit(read_story())
        self.assertEqual(int(video["nb_frames"]), cut["frames"])
        self.assertAlmostEqual(float(info["format"]["duration"]), cut["frames"] / FPS, places=2)
        for actual, expected in zip(info["chapters"], cut["scenes"], strict=True):
            self.assertEqual(actual["tags"]["title"], expected["title"])
            self.assertAlmostEqual(float(actual["start_time"]), expected["frame"] / FPS, places=3)
            self.assertAlmostEqual(
                float(actual["end_time"]), (expected["frame"] + expected["frames"]) / FPS, places=3
            )


if __name__ == "__main__":
    unittest.main()
