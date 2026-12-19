"""What has to hold for NarraCut to run on Windows as on a Mac."""

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "narracut"


class TextIsUtf8(unittest.TestCase):
    def test_every_text_file_is_read_and_written_as_utf8(self):
        # Windows defaults to cp1252: a Spanish transcript read without an encoding breaks.
        missing = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("read_text", "write_text")
                    and not any(k.arg == "encoding" for k in node.keywords)
                ):
                    missing.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
