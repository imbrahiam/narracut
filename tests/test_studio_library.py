import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from narracut.studio import library


class ProjectLibrary(unittest.TestCase):
    def test_first_launch_and_forget(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            example = home / "example"
            plan = example / "draft/plan.json"
            plan.parent.mkdir(parents=True)
            plan.touch()
            with patch.object(library, "EXAMPLE", example):
                self.assertEqual(library.recent(home)[0]["path"], str(example))
                library.update(home, example)
                self.assertEqual(library.recent(home), [])
                self.assertTrue(plan.exists())

    def test_unique_and_latest_first(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            for name in ("a", "b", "a"):
                library.update(home, home / name, name)
            self.assertEqual([r["name"] for r in library.recent(home)][:2], ["a", "b"])
            self.assertEqual(sum(r["name"] == "a" for r in library.recent(home)), 1)

    def test_archive_import_updates_recents_in_one_write(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            library.update(home, home / "a", "old")
            with patch.object(
                Path, "replace", autospec=True, side_effect=Path.replace
            ) as replace:
                library.update_many(
                    home, [(home / "a", "new"), (home / "b", "b"), (home / "a", "dupe")]
                )
                replace.assert_called_once()
            self.assertEqual(
                [r["name"] for r in library.recent(home)][:2], ["new", "b"]
            )
            rows = library.update_many(home, ((str(i), str(i)) for i in range(100)))
            self.assertEqual([r["name"] for r in rows], [str(i) for i in range(50)])
