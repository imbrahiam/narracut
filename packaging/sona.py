"""Entry point for the packaged Sona app (PyInstaller)."""

import os
import sys
from pathlib import Path

if sys.platform == "darwin" and hasattr(sys, "_MEIPASS"):
    # The PySide6 hook leaves QtWebEngine's helper and resources where Qt won't look.
    base = Path(sys._MEIPASS)
    helper = base / "webengine/QtWebEngineProcess.app/Contents/MacOS/QtWebEngineProcess"
    resources = base / "PySide6/Qt/lib/QtWebEngineCore.framework/Versions/A/Resources"
    if helper.is_file():
        os.environ.setdefault("QTWEBENGINEPROCESS_PATH", str(helper))
    if resources.is_dir():
        os.environ.setdefault("QTWEBENGINE_RESOURCES_PATH", str(resources))
        os.environ.setdefault("QTWEBENGINE_LOCALES_PATH", str(resources / "qtwebengine_locales"))

from narracut.studio.desktop import main  # noqa: E402

main()
