import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narracut.studio.engine import Project

try:
    from narracut.studio import overview
except ModuleNotFoundError as err:
    if err.name != "PySide6":
        raise
    overview = None


@unittest.skipIf(overview is None, "requires studio extra")
class OverviewTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(tmp) / "test.wav"
        audio = np.zeros((1025, 2))
        audio[0, 0] = 0.5
        audio[-1, 1] = -0.75
        sf.write(path, audio, 48000)
        self.p = Project(path)
        self.enterContext(patch.object(overview, "CACHE", Path(tmp) / "cache"))

    def test_tail_and_cache(self):
        data = overview.index_audio(self.p, lambda: False, lambda n: None)
        np.testing.assert_allclose(data[:, 0], [0.5, 0, 0.75])
        with patch.object(sf, "SoundFile", side_effect=AssertionError):
            saved = overview.index_audio(self.p, lambda: False, lambda n: None)
        np.testing.assert_allclose(data, saved, atol=1 / 65535)
        self.assertEqual(overview.envelope(data, 0, self.p.total, 1)[0, 0], 0.75)
        self.assertEqual(overview.envelope(data, 1024, 1025, 100)[-1, 0], 0.75)

    def test_cancelled(self):
        self.assertIsNone(overview.index_audio(self.p, lambda: True, lambda n: None))
        self.assertFalse(overview.CACHE.exists())


class PeakTests(unittest.TestCase):
    def test_native_and_fallback_match_at_all_scales(self):
        from narracut.studio import peaks

        rng = np.random.default_rng(9123)
        for channels in (1, 2):
            for frames, bins in [
                (1, 12),
                (3, 5),
                (512, 512),
                (2699, 37),
                (384000, 2048),
            ]:
                samples = rng.standard_normal((frames, channels), dtype=np.float32)
                expected = np.maximum.reduceat(
                    np.abs(samples).max(axis=1), np.arange(bins) * frames // bins
                )
                np.testing.assert_array_equal(
                    peaks.reduce_peaks(samples, bins), expected
                )
                with patch.object(peaks, "_native", None):
                    np.testing.assert_array_equal(
                        peaks.reduce_peaks(samples, bins), expected
                    )
