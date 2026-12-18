import json
import unittest
from pathlib import Path

from narracut.asr.context import identify, rank


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(Path("references/jungle-juice.json").read_text())
        self.rows = [
            {"start": 0, "end": 6, "text": "Su Chan, alas de insecto, libélula."},
            {
                "start": 7,
                "end": 12,
                "text": "Universidad, vídeo del insecto gigante. Le pusimos Bruno.",
            },
        ]

    def test_evidence(self):
        result = identify(self.rows, [self.profile])
        self.assertEqual(result["title"], "Jungle Juice")
        self.assertEqual(result["scenes"][0]["episode"], 1)
        self.assertEqual(result["aliases"], self.rows[1:])
        self.assertEqual(result["variants"][0]["compare"], "Suchan Jang")

    def test_no_forced_match(self):
        self.assertFalse(identify(self.rows[1:], [self.profile])["candidates"])
        self.assertNotIn("title", identify(self.rows, [self.profile, self.profile]))

    def test_unrelated_distant_scenes(self):
        self.rows[1]["text"] = "insecto gigante"
        self.rows.append({"start": 150, "end": 160, "text": "Universidad, vídeo."})
        self.assertFalse(identify(self.rows, [self.profile])["scenes"])

    def test_rank(self):
        episodes = [
            {
                "name": "Opening",
                "season": 1,
                "number": 1,
                "url": "test",
                "summary": "<p>Light Yagami at school</p>",
            }
        ]
        self.assertFalse(rank(episodes, ["light", "Light"]))
        self.assertEqual(rank(episodes, ["light yagami", "school"])[0]["number"], 1)
