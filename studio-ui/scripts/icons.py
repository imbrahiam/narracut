"""Render the Sona vector with Qt, then package native launch icons."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

root = Path(__file__).resolve().parents[2]
assets = root / "studio-ui/public"
source = QSvgRenderer(str(assets / "sona.svg"))
if not source.isValid():
    raise ValueError("Invalid SVG")
image = QImage(2048, 2048, QImage.Format.Format_ARGB32_Premultiplied)
image.fill(Qt.transparent)
painter = QPainter(image)
source.render(painter)
painter.end()
with TemporaryDirectory() as tmp:
    raw = Path(tmp) / "source.png"
    image.save(str(raw))
    logo = Image.open(raw).resize((1024, 1024), Image.Resampling.LANCZOS)
    logo.save(assets / "sona.png")
    logo.save(
        assets / "sona.ico",
        sizes=[(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)],
    )
    if shutil.which("iconutil"):
        folder = Path(tmp) / "Sona.iconset"
        folder.mkdir()
        resources = root / "Sona.app/Contents/Resources"
        resources.mkdir(exist_ok=True)
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                n = size * scale
                tile = Image.new("RGBA", (n, n))
                edge = round(n * 0.824)
                tile.alpha_composite(
                    logo.resize((edge, edge), Image.Resampling.LANCZOS),
                    ((n - edge) // 2,) * 2,
                )
                suffix = "@2x" if scale == 2 else ""
                tile.save(folder / f"icon_{size}x{size}{suffix}.png")
        subprocess.run(
            ["iconutil", "-c", "icns", folder, "-o", resources / "Sona.icns"],
            check=True,
        )
