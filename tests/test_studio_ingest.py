import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from narracut.studio import ingest
from narracut.studio.engine import Project, read


class ImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "out"
        self.file = self.base / "Capítulo_01.wav"
        sf.write(self.file, np.linspace(-0.25, 0.25, 48000), 48000)
        self.stop = threading.Event()
        self.notify = Mock()

    def prepare(self, path, normalize=False):
        return ingest.prepare(path, "", normalize, self.stop, self.notify, self.root)

    def test_search_and_open(self):
        tools = ingest.MediaTools()
        result = tools.run(
            "buscar_audio",
            {"consulta": "capitulo 01", "carpeta": str(self.base)},
            self.notify,
            self.stop,
        )
        token = result["resultados"][0]["id"]
        with patch.object(ingest, "ROOT", self.root):
            tools.run(
                "preparar_proyecto",
                {"fuente": token, "nombre": "Demo", "ajuste": "original"},
                self.notify,
                self.stop,
            )
        session = next(iter(tools.projects.values()))
        project = Project(read(session)["origin"], session=session)
        self.assertEqual(project.total, 48000)
        self.assertEqual(project.source.suffix, ".flac")
        np.testing.assert_array_equal(sf.read(project.source)[0], sf.read(self.file)[0])

    def test_normalization(self):
        before = self.file.read_bytes()
        folder, rows = self.prepare(self.file, True)
        samples, _ = sf.read(read(Path(rows[0]["path"]))["origin"])
        self.assertAlmostEqual(max(abs(samples)), 10 ** (-1 / 20), places=6)
        self.assertEqual((folder / "Originales" / self.file.name).read_bytes(), before)
        self.assertEqual(self.file.read_bytes(), before)

    def test_archive(self):
        path = self.base / "bundle.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.write(self.file, "../../escape.wav")
            z.write(self.file, "b/escape.wav")
            z.writestr("test.cmd", "unused")
        folder, rows = self.prepare(path)
        self.assertEqual(len(rows), 2)
        self.assertFalse((self.root / "escape.wav").exists())
        self.assertFalse(list(folder.rglob("*.cmd")))
        for row in rows:
            self.assertTrue(Path(row["path"]).is_relative_to(folder))

    def test_cancel_removes_partial_import(self):
        self.notify.side_effect = lambda *_: self.stop.set()
        with self.assertRaises(InterruptedError):
            self.prepare(self.file)
        self.assertFalse(list(self.root.iterdir()))
        self.assertTrue(self.file.exists())

    def test_reject_unrequested_url_and_local_network(self):
        tools = ingest.MediaTools()
        tools.message("Busca demo")
        with self.assertRaises(ValueError):
            tools.run(
                "preparar_proyecto",
                {"fuente": "https://example.com/a.wav"},
                self.notify,
                self.stop,
            )
        for url in [
            "https://127.0.0.1/file",
            "https://[::1]/",
            "http://example.com",
            "https://x:y@example.com/",
        ]:
            with self.assertRaises(ValueError):
                ingest.public_connection(url)

    def test_audacity_open(self):
        path = self.base / "demo.aup4"
        path.touch()
        Path(str(path) + "-wal").touch()
        with self.assertRaisesRegex(ValueError, "cierra"):
            self.prepare(path)
        self.assertFalse(list(self.root.iterdir()))

    def test_mono_decode_preserves_levels_and_channel_count(self):
        decoded = ingest.decode(self.file, self.base / "mono.wav", self.stop)
        np.testing.assert_array_equal(sf.read(decoded)[0], sf.read(self.file)[0])

    def test_original_mp3_peaks_are_not_clipped(self):
        path = self.base / "loud.mp3"
        sf.write(path, np.clip(np.sin(np.arange(48000) * 0.06) * 10, -1, 1), 48000)
        audio, _ = sf.read(path)
        self.assertGreater(np.abs(audio).max(), 1)
        folder, rows = self.prepare(path)
        source = read(Path(rows[0]["path"]))["origin"]
        np.testing.assert_array_equal(sf.read(source)[0], audio)
        self.assertFalse(list(folder.rglob("*.flac")))

    def test_normalized_extraction_keeps_only_original_and_working_audio(self):
        archive = self.base / "bundle.zip"
        surround = self.base / "surround.wav"
        sf.write(surround, np.tile(sf.read(self.file)[0][:, None], (1, 6)), 48000)
        with zipfile.ZipFile(archive, "w") as z:
            z.write(surround, surround.name)
        folder, rows = self.prepare(archive, True)
        self.assertFalse(list(folder.rglob("*.wav")))
        self.assertFalse((folder / "Extraídos").exists())
        self.assertEqual(
            (folder / "Originales" / archive.name).read_bytes(), archive.read_bytes()
        )
        source = read(Path(rows[0]["path"]))["origin"]
        self.assertEqual(sf.info(source).channels, 2)
        self.assertAlmostEqual(
            float(np.abs(sf.read(source)[0]).max()), 10 ** (-1 / 20), places=6
        )

    def test_archive_retains_extracted_source_if_editor_uses_it(self):
        archive = self.base / "source.zip"
        path = self.base / "voice.flac"
        sf.write(path, sf.read(self.file)[0], 48000)
        with zipfile.ZipFile(archive, "w") as z:
            z.write(path, path.name)
        folder, rows = self.prepare(archive)
        source = Path(read(Path(rows[0]["path"]))["origin"])
        self.assertTrue(source.parent.samefile(folder / "Extraídos"))
        self.assertEqual(source.read_bytes(), path.read_bytes())

    def test_unicode_download_preserves_signature(self):
        from unittest.mock import MagicMock

        conn = MagicMock()
        response = conn.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.headers.get_filename.return_value = None
        response.getheader.return_value = None
        response.read.side_effect = [self.file.read_bytes(), b""]
        with patch.object(ingest, "public_connection", return_value=conn):
            path = ingest.download(
                "https://example.com/voz/niño.wav?key=a%2B%3D&code=2",
                self.base,
                self.stop,
                self.notify,
            )
        self.assertEqual(
            conn.request.call_args.args[1], "/voz/ni%C3%B1o.wav?key=a%2B%3D&code=2"
        )
        self.assertEqual(path.name, "niño.wav")
