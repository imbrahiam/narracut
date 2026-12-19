"""Sona updates itself from the collaboration relay (relay.py serves /v1/app).

The relay only answers someone holding a project key, so an invitation is also the
key to install and update Sona: the repository can stay private. A packaged Sona
checks once per launch, downloads a newer package in the background, verifies its
SHA-256 and installs it when Sona closes (or at once, on Reiniciar y actualizar).
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path

from . import astra, library, sync

CHANNEL = astra.HOME / "actualizaciones.json"  # {"url": relay, "token": a project key}
VERSION_FILE = Path(__file__).parent / "VERSION"  # written into packaged builds


def current():
    try:
        return VERSION_FILE.read_text().strip()
    except OSError:
        try:
            return metadata.version("narracut")
        except metadata.PackageNotFoundError:
            return "0"


def newer(a, b):
    """Whether version a is later than b ("0.2.12" > "0.2.9")."""
    parse = lambda v: tuple(int(x) for x in v.split(".") if x.isdigit())  # noqa: E731
    return parse(a) > parse(b)


def remember(url, token):
    CHANNEL.parent.mkdir(parents=True, exist_ok=True)
    CHANNEL.write_text(json.dumps({"url": url, "token": token}))


def channel():
    """Where updates come from: the saved channel, else any synced project's relay."""
    try:
        data = json.loads(CHANNEL.read_text())
        if data.get("url") and data.get("token"):
            return data
    except (OSError, ValueError):
        pass
    for row in library.recent(astra.HOME):
        path = Path(row["path"])
        config = sync.read_config(path if path.is_dir() else path.parent)
        if config:
            remember(config["url"], config["token"])
            return {"url": config["url"], "token": config["token"]}
    return None


def package():
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    return f"Sona-{'macos' if sys.platform == 'darwin' else 'windows'}-{arch}.zip"


def get(url, token, timeout=30):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    return urllib.request.urlopen(req, timeout=timeout)


def check(chan=None):
    """The newer release's entry for this machine, or None."""
    chan = chan or channel()
    if not chan:
        return None
    with get(chan["url"].rstrip("/") + "/v1/app", chan["token"]) as reply:
        manifest = json.load(reply)
    entry = manifest.get("files", {}).get(package())
    if not entry or not newer(manifest.get("version", "0"), current()):
        return None
    return {**entry, "name": package(), "version": manifest["version"]}


def download(entry, chan=None, folder=None):
    """Fetch the package, verify its SHA-256 and return its path."""
    chan = chan or channel()
    folder = Path(folder or astra.HOME / "actualizaciones")
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{entry['version']}-{entry['name']}"
    if final.is_file() and hashlib.sha256(final.read_bytes()).hexdigest() == entry["sha256"]:
        return final
    partial = final.with_suffix(".partial")
    sha = hashlib.sha256()
    with get(chan["url"].rstrip("/") + "/v1/app/" + entry["name"], chan["token"], 120) as reply, \
            partial.open("wb") as out:
        while block := reply.read(1024 * 1024):
            sha.update(block)
            out.write(block)
    if sha.hexdigest() != entry["sha256"]:
        partial.unlink(missing_ok=True)
        raise ValueError("La actualización descargada no coincide; se volverá a intentar.")
    os.replace(partial, final)
    for old in folder.glob("*.zip"):
        if old != final:
            old.unlink(missing_ok=True)
    return final


WINDOWS = r"""param($Wait, $Zip, $Target)
$ErrorActionPreference = "Stop"
Wait-Process -Id $Wait -ErrorAction SilentlyContinue
$work = Join-Path $env:TEMP ("sona-update-" + [guid]::NewGuid().ToString("N"))
Expand-Archive -Path $Zip -DestinationPath $work -Force
Get-ChildItem -Recurse -File (Join-Path $work "Sona") | Unblock-File
if (Test-Path $Target) { Remove-Item -Recurse -Force $Target }
Move-Item (Join-Path $work "Sona") $Target
Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
Start-Process (Join-Path $Target "Sona.exe")
"""

MAC = """while kill -0 "$1" 2>/dev/null; do sleep 0.5; done
work=$(mktemp -d)
ditto -x -k "$2" "$work" && rm -rf "$3" && mv "$work/Sona.app" "$3" && xattr -dr com.apple.quarantine "$3"
rm -rf "$work"
open "$3"
"""


def apply(path):
    """Install the downloaded package once this process exits, then reopen Sona."""
    if not getattr(sys, "frozen", False):
        raise ValueError("Solo la app instalada se actualiza sola.")
    scripts = Path(tempfile.mkdtemp(prefix="sona-update-"))
    if sys.platform == "win32":
        script = scripts / "update.ps1"
        script.write_text(WINDOWS, encoding="utf-8")
        target = Path(sys.executable).resolve().parent
        flags = 0x00000008 | 0x00000200 | 0x08000000  # detached, new group, no window
        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
             "-File", str(script), "-Wait", str(os.getpid()), "-Zip", str(path), "-Target", str(target)],
            creationflags=flags, close_fds=True,
        )
    else:
        script = scripts / "update.sh"
        script.write_text(MAC)
        bundle = Path(sys.executable).resolve().parents[2]  # Sona.app/Contents/MacOS/Sona
        subprocess.Popen(["/bin/sh", str(script), str(os.getpid()), str(path), str(bundle)],
                         start_new_session=True, close_fds=True)
