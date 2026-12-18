import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from narracut.visual.library import index
from narracut.visual.match_video import locate
from narracut.visual.sync_map import runs


class ProductionTests(unittest.TestCase):
    def test_repeat_read(self):
        with (
            TemporaryDirectory() as folder,
            patch(
                "narracut.visual.library.fetch",
                return_value=b'<img data-url="x" class="_images"><img src="logo">',
            ) as f,
        ):
            for _ in range(2):
                self.assertEqual(
                    index("https://www.webtoons.com/1", Path(folder))[1], ["x"]
                )
            self.assertEqual(f.call_count, 1)

    def test_location(self):
        x = np.random.default_rng(42).normal(size=(2000, 5))
        t, s = locate(x, x[873:1273] * 0.2 + 3)
        self.assertAlmostEqual(t, 8.73)
        self.assertGreater(s, 0.99)

    def test_offsets(self):
        data = [(i, 2 if i < 4 else 3.44, 0.9) for i in range(8)]
        self.assertEqual(runs(data), [[0, 4, 2, 4], [4, 8, 3.44, 4]])
        self.assertFalse(runs([(1, 7, 0.1)]))
