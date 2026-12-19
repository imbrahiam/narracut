#!/bin/sh
# Publish a GitHub release of Sona to the collaboration relay, from which
# collaborators install (install-windows.ps1 -Code) and every Sona updates itself.
#   packaging/publish-update.sh v0.2.12
# Needs `ssh server` (the VPS running the sona-relay container). The VPS downloads
# the packages from the public release itself: nothing large crosses this machine.
set -eu
tag="$1"
version="${tag#v}"
ssh server "TAG='$tag' VERSION='$version' python3 -" <<'PY'
import hashlib, json, os, shutil, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

tag, version = os.environ["TAG"], os.environ["VERSION"]
data = Path("/opt/sona-relay/data")
new = data / "app.new"
shutil.rmtree(new, ignore_errors=True)
new.mkdir()
base = f"https://github.com/imbrahiam/narracut/releases/download/{tag}/"
names = ["Sona-macos-arm64.zip", "Sona-windows-x64.zip", "Sona-windows-arm64.zip"]

def fetch(name):
    sha, size = hashlib.sha256(), 0
    with urllib.request.urlopen(base + name, timeout=120) as r, (new / name).open("wb") as f:
        while block := r.read(1 << 20):
            sha.update(block)
            f.write(block)
            size += len(block)
    return name, {"sha256": sha.hexdigest(), "size": size}

with ThreadPoolExecutor(3) as pool:
    files = dict(pool.map(fetch, names))
(new / "manifest.json").write_text(json.dumps({"version": version, "files": files}, indent=1))
# Swap in one step: a reader sees the old release or the new one, never half of each.
old = data / "app.old"
shutil.rmtree(old, ignore_errors=True)
if (data / "app").exists():
    (data / "app").rename(old)
new.rename(data / "app")
shutil.rmtree(old, ignore_errors=True)
print(json.dumps({"version": version, "files": sorted(files)}))
PY
