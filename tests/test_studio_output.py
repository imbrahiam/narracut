import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from narracut.studio import output
except (ModuleNotFoundError, OSError) as exc:  # sounddevice needs PortAudio
    output = None

LISTED = [
    {"name": "Micrófono", "max_output_channels": 0},
    {"name": "Altavoces", "max_output_channels": 2},
    {"name": "Interfaz", "max_output_channels": 4},
]


@unittest.skipIf(output is None, "requires sounddevice")
class OutputTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(output, "FILE", tmp / "salida.json"))
        self.enterContext(patch.object(output.sd, "query_devices", return_value=LISTED))
        self.enterContext(patch.object(output.sd.default, "device", [0, 1]))

    def test_choice_is_kept_by_name_and_falls_back_to_the_default(self):
        self.assertEqual(output.resolve(), (None, 2))
        output.choose("Interfaz")
        self.assertEqual(output.resolve(), (2, 4))
        self.assertEqual([d["name"] for d in output.devices(refresh=False)], ["Altavoces", "Interfaz"])
        with patch.object(output.sd, "query_devices", return_value=LISTED[:2]):
            self.assertEqual(output.resolve(), (None, 2))  # unplugged
        with self.assertRaises(ValueError):
            output.choose("Micrófono")
        output.choose(None)
        self.assertIsNone(output.chosen())

    def test_channels_match_the_stream(self):
        mono = np.ones((3, 1), dtype="float32")
        stereo = np.array([[1, 3]] * 3, dtype="float32")
        self.assertEqual(output.fit(mono, 2).shape, (3, 2))
        self.assertEqual(output.fit(stereo, 1)[0, 0], 2)
        self.assertEqual(output.fit(stereo, 4)[0].tolist(), [1, 3, 0, 0])
        self.assertEqual(output.stream_channels(1), 1)
        self.assertEqual(output.stream_channels(8), 2)


if __name__ == "__main__":
    unittest.main()
