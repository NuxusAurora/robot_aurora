"""Check the motion, original narration timing and short-film output."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from preview import DURATION, FLOOR, FPS, STEP_SECONDS, TOTAL_STEPS, VOICE, WALK_END, WALK_START
from preview import SIZE, frame, gait, make_ticks, track_x


class MotionTests(unittest.TestCase):
    def test_steps_alternate_and_count_only_at_landing(self):
        for number in range(1, TOTAL_STEPS + 1):
            when = WALK_START + number * STEP_SECONDS
            previous = gait(when - STEP_SECONDS)
            swing = gait(when - STEP_SECONDS / 2)
            landed = gait(when)
            active = number % 2
            with self.subTest(step=number):
                self.assertEqual(swing.landed, number - 1)
                self.assertEqual(landed.landed, number)
                self.assertEqual(landed.feet[active], (track_x(number), FLOOR))
                self.assertLess(swing.feet[active][1], FLOOR)
                self.assertEqual(swing.feet[1-active], previous.feet[1-active])

    def test_robot_holds_still_after_tenth_landing(self):
        end = gait(WALK_END)
        self.assertEqual(end.landed, TOTAL_STEPS)
        self.assertEqual(end, gait(DURATION - 1 / FPS))
        self.assertTrue(all(y == FLOOR for _, y in end.feet))
        self.assertEqual(gait(0).landed, 0)

    def test_original_voice_cues_and_frame_size(self):
        self.assertLess(0, VOICE[0][0])
        self.assertLessEqual(VOICE[0][1], VOICE[1][0])
        self.assertLess(VOICE[1][1], WALK_END)
        for t in (0, VOICE[0][0], WALK_START + 0.4, WALK_END, DURATION - 1 / FPS):
            self.assertEqual(frame(t).size, SIZE)

    def test_sound_effects_align_with_landings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ticks.wav"
            make_ticks(path)
            with wave.open(str(path), "rb") as audio:
                rate = audio.getframerate()
                self.assertEqual(audio.getnframes(), DURATION * rate)
                for number in range(1, TOTAL_STEPS + 1):
                    offset = round((WALK_START + number * STEP_SECONDS) * rate)
                    audio.setpos(offset - 10)
                    self.assertEqual(audio.readframes(10), bytes(20))
                    self.assertNotEqual(audio.readframes(120), bytes(240))


if __name__ == "__main__":
    unittest.main()
