# PyInstaller spec for Sona. Build from the repo root:
#   uv run --extra studio --with pyinstaller pyinstaller packaging/sona.spec
import sys
from pathlib import Path

import tomllib

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).parent
with open(root / "pyproject.toml", "rb") as f:
    version = tomllib.load(f)["project"]["version"]
# The packaged app knows its own version, to compare with the relay's release.
stamp = Path(workpath) / "VERSION"
stamp.parent.mkdir(parents=True, exist_ok=True)
stamp.write_text(version)
studio = root / "narracut" / "studio"
native = {"darwin": ["peaks.dylib"], "win32": ["peaks.dll", "peaks-arm64.dll"]}.get(sys.platform, [])
datas = [
    (str(studio / "ui"), "narracut/studio/ui"),
    (str(studio / "icons"), "narracut/studio/icons"),
    *[(str(studio / "native" / n), "narracut/studio/native") for n in native],
    *collect_data_files("imageio_ffmpeg"),
    (str(stamp), "narracut/studio"),
]
if sys.platform == "darwin":
    # The PySide6 hook copies an empty Versions/A/Helpers; ship the real helper app.
    import PySide6

    helper = Path(PySide6.__file__).parent / "Qt/lib/QtWebEngineCore.framework/Helpers/QtWebEngineProcess.app"
    datas.append((str(helper), "webengine/QtWebEngineProcess.app"))
icon = str(root / "Sona.app/Contents/Resources/Sona.icns") if sys.platform == "darwin" else str(studio / "ui" / "sona.ico")

a = Analysis(
    [str(root / "packaging" / "sona.py")],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=collect_submodules("narracut.studio"),
    excludes=["tkinter", "matplotlib", "torch", "mlx", "PySide6.Qt3DCore", "PySide6.QtCharts"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Sona", console=False, icon=icon)
coll = COLLECT(exe, a.binaries, a.datas, name="Sona")
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Sona.app",
        icon=icon,
        bundle_identifier="com.narracut.sona",
        info_plist={
            "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription": "Sona plays and analyses audio.",
            "CFBundleShortVersionString": version,
            "CFBundleVersion": version,
        },
    )
