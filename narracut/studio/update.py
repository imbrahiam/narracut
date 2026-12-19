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
RELEASES = "https://api.github.com/repos/imbrahiam/narracut/releases/latest"  # public repo
VERSION_FILE = Path(__file__).parent / "VERSION"  # written into packaged builds


def current():
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip()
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
    CHANNEL.write_text(json.dumps({"url": url, "token": token}), encoding="utf-8")


def channel():
    """Where updates come from: the saved channel, else any synced project's relay."""
    try:
        data = json.loads(CHANNEL.read_text(encoding="utf-8"))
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


def get(url, token=None, timeout=30):
    headers = {"Authorization": "Bearer " + token} if token else {"Accept": "application/vnd.github+json"}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def from_github():
    """The latest public GitHub release's package for this machine, with its digest."""
    with get(RELEASES) as reply:
        release = json.load(reply)
    asset = next((a for a in release.get("assets", []) if a.get("name") == package()), None)
    digest = (asset or {}).get("digest") or ""
    if not asset or not digest.startswith("sha256:"):
        return None
    return {"version": release.get("tag_name", "v0").lstrip("v"), "name": package(),
            "sha256": digest.removeprefix("sha256:"), "url": asset["browser_download_url"]}


def check(chan=None):
    """The newer release's entry for this machine, or None: from the collaboration relay
    when this machine has an invitation, else from the public GitHub release."""
    chan = chan or channel()
    entry = None
    if chan:
        try:
            with get(chan["url"].rstrip("/") + "/v1/app", chan["token"]) as reply:
                manifest = json.load(reply)
            found = manifest.get("files", {}).get(package())
            if found:
                entry = {**found, "name": package(), "version": manifest["version"],
                         "url": chan["url"].rstrip("/") + "/v1/app/" + package(), "token": chan["token"]}
        except (OSError, ValueError, KeyError):
            entry = None
    if entry is None:
        entry = from_github()
    if not entry or not newer(entry["version"], current()):
        return None
    return entry


def download(entry, chan=None, folder=None):
    """Fetch the package, verify its SHA-256 and return its path."""
    folder = Path(folder or astra.HOME / "actualizaciones")
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"{entry['version']}-{entry['name']}"
    if final.is_file() and hashlib.sha256(final.read_bytes()).hexdigest() == entry["sha256"]:
        return final
    partial = final.with_suffix(".partial")
    sha = hashlib.sha256()
    with get(entry["url"], entry.get("token"), 120) as reply, partial.open("wb") as out:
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
$log = Join-Path $env:TEMP "sona-update.log"
function Log($msg) { "[{0}] {1}" -f (Get-Date -Format "s"), $msg | Out-File -FilePath $log -Append -Encoding utf8 }
function Stop-Lingerers {
    foreach ($name in @("Sona", "QtWebEngineProcess")) {
        Get-Process -Name $name -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith($Target) } |
            Stop-Process -Force -ErrorAction SilentlyContinue
    }
}
function Clean-Leftovers {
    # Residues of earlier runs: unpack folders, last run's script folder and set-aside installs.
    $own = Split-Path $PSCommandPath
    Get-ChildItem $env:TEMP -Directory -Filter "sona-update-*" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -ne $own } |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem (Split-Path $Target) -Directory -Filter "Sona.old-*" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -ne $Target } |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
"" | Out-File -FilePath $log -Encoding utf8 -Force
$backup = $null
$work = $null
$fromBackup = $false
try {
    Log "inicio: zip=$Zip target=$Target"
    Clean-Leftovers
    # Unpack before waiting for Sona to exit wastes no time once it closes.
    $work = Join-Path $env:TEMP ("sona-update-work-" + [guid]::NewGuid().ToString("N"))
    Expand-Archive -Path $Zip -DestinationPath $work -Force
    Get-ChildItem -Recurse -File (Join-Path $work "Sona") | Unblock-File
    Wait-Process -Id $Wait -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 350
    Stop-Lingerers  # WebEngine helpers outlive the main window and lock the DLLs
    if (Test-Path $Target) {
        # Rename the old install aside (instant) instead of deleting thousands
        # of files while something may still hold them; delete it after relaunch.
        $backup = "$Target.old-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
        $moved = $false
        for ($attempt = 0; $attempt -lt 24 -and -not $moved; $attempt++) {
            try { Move-Item $Target $backup; $moved = $true }
            catch { Stop-Lingerers; Start-Sleep -Milliseconds 250 }
        }
        if (-not $moved) { throw "No se pudo apartar la instalación anterior de Sona." }
    }
    Move-Item (Join-Path $work "Sona") $Target
    $exe = Join-Path $Target "Sona.exe"
    if (-not (Test-Path $exe)) { throw "La actualización no contiene Sona.exe." }
    Start-Process -FilePath $exe -WorkingDirectory $Target
    Log "actualizado y relanzado"
    if ($backup) { Remove-Item -Recurse -Force $backup -ErrorAction SilentlyContinue }
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
    Remove-Item (Split-Path $PSCommandPath) -Recurse -Force -ErrorAction SilentlyContinue
} catch {
    Log ("ERROR: " + $_.Exception.Message)
    if ($work) { Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue }
    # Never leave the user without Sona: relaunch whatever install remains.
    try {
        $exe = Join-Path $Target "Sona.exe"
        if ((Test-Path $exe) -and -not (Get-Process Sona -ErrorAction SilentlyContinue)) {
            Start-Process -FilePath $exe -WorkingDirectory $Target
            if ($backup) { Remove-Item -Recurse -Force $backup -ErrorAction SilentlyContinue }
        } elseif ($backup -and (Test-Path (Join-Path $backup "Sona.exe"))) {
            $fromBackup = $true  # the set-aside folder is the running install now; keep it
            Start-Process -FilePath (Join-Path $backup "Sona.exe") -WorkingDirectory $backup
        }
    } catch { Log ("ERROR al relanzar: " + $_.Exception.Message) }
    Remove-Item (Split-Path $PSCommandPath) -Recurse -Force -ErrorAction SilentlyContinue
}
"""

MAC = """while kill -0 "$1" 2>/dev/null; do sleep 0.5; done
work=$(mktemp -d)
trap 'rm -rf "$work" "$(dirname "$0")"' EXIT
ditto -x -k "$2" "$work" && rm -rf "$3" && mv "$work/Sona.app" "$3" && xattr -dr com.apple.quarantine "$3"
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
        script.write_text(MAC, encoding="utf-8")
        bundle = Path(sys.executable).resolve().parents[2]  # Sona.app/Contents/MacOS/Sona
        subprocess.Popen(["/bin/sh", str(script), str(os.getpid()), str(path), str(bundle)],
                         start_new_session=True, close_fds=True)
