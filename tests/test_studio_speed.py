import unittest

import numpy as np

from narracut.studio.speed import Stretch


class SpeedTests(unittest.TestCase):
    def test_faster_keeps_pitch_and_level(self):
        rate = 16000
        t = np.arange(rate * 3) / rate
        tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[:, None]
        for speed in (1.25, 1.5, 2.0):
            st = Stretch(speed, rate, 1)
            out = np.concatenate([st.feed(tone[i:i + 1024]) for i in range(0, len(tone), 1024)])
            self.assertAlmostEqual(len(tone) / len(out), speed, delta=0.05)
            spectrum = np.abs(np.fft.rfft(out[:, 0] * np.hanning(len(out))))
            self.assertAlmostEqual(np.argmax(spectrum) * rate / len(out), 220, delta=2)
            self.assertAlmostEqual(float(np.abs(out[rate // 2:-rate // 2]).max()), 0.3, delta=0.02)


if __name__ == "__main__":
    unittest.main()
