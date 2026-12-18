import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from narracut.visual import acquire
from narracut.visual.refine import seam
from narracut.visual.scenes import split
from narracut.visual.sources import parse


class VisualTest(unittest.TestCase):
    def test_seam_text(self):
        im = Image.new("RGB", (200, 600), "white")
        draw = ImageDraw.Draw(im)
        for y in [15, 420]:
            draw.rectangle((5, y, 195, y + 155), fill="blue")
        self.assertEqual(len(split(im, [])), 2)
        protected = [{"box": [40, 160, 90, 450]}]
        self.assertEqual(len(split(im, protected)), 1)

    def test_slanted(self):
        im = Image.new("RGB", (300, 600), "white")
        d = ImageDraw.Draw(im)
        d.polygon([(0, 0), (299, 0), (299, 200), (0, 320)], fill="black")
        d.polygon([(0, 400), (299, 280), (299, 599), (0, 599)], fill="blue")
        cut = seam(im, [])
        self.assertGreater(cut[0], cut[-1])
        with self.assertRaises(ValueError):
            seam(im, [{"box": [0, 305, 80, 390]}])

    def test_cache_and_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            for i in (1, 2):
                Image.new("RGB", (100, 240), (52 * i, 40, 30)).save(
                    root / f"{i:04}.img", "PNG"
                )
            with (
                patch("narracut.visual.acquire.index", return_value=(root, ["a", "b"])),
                patch("narracut.visual.acquire.read", side_effect=AssertionError),
            ):
                for _ in range(2):
                    acquire.prepare("https://www.webtoons.com/example", 1, 1, out, True)
            self.assertEqual(
                len(json.loads((out / "scenes.json").read_text())["scenes"]), 1
            )
            with Image.open(out / "001.png") as im:
                self.assertEqual(im.size, (100, 480))
                self.assertEqual(im.getpixel((10, 240)), (104, 40, 30))

    def test_unrelated_title(self):
        self.assertFalse(
            parse(
                "tapas", '<a href="/series/solo">Solo Leveling 2</a>', "Solo Leveling"
            )
        )

    def test_chapter_query(self):
        with patch("narracut.visual.acquire.read", return_value=b'{"data":[]}') as read:
            acquire.chapters("496b7402-6272-46b5-bf99-1f216acd20df", "12", "es")
            url = read.call_args.args[0]
            self.assertIn("/chapter?", url)
            self.assertIn("chapter=12", url)
            self.assertIn("=es", url)

    def test_empty_window(self):
        self.assertFalse(
            split(Image.fromarray(np.full((150, 80, 3), 255, dtype=np.uint8)), [])
        )
