#!/bin/sh
# Publish a GitHub release of Sona to the collaboration relay, from which
# collaborators install (install-windows.ps1 -Code) and every Sona updates itself.
#   packaging/publish-update.sh v0.2.12
# Needs gh signed in and `ssh server` (the VPS running the sona-relay container).
set -eu
tag="$1"
version="${tag#v}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
gh release download "$tag" --repo imbrahiam/narracut --pattern 'Sona-*.zip' --dir "$work"
python3 - "$work" "$version" <<'PY'
import hashlib, json, sys
from pathlib import Path
work, version = Path(sys.argv[1]), sys.argv[2]
files = {}
for p in sorted(work.glob("Sona-*.zip")):
    sha = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(1 << 20):
            sha.update(block)
    files[p.name] = {"sha256": sha.hexdigest(), "size": p.stat().st_size}
(work / "manifest.json").write_text(json.dumps({"version": version, "files": files}, indent=1))
print(json.dumps({"version": version, "files": sorted(files)}))
PY
ssh server 'mkdir -p /opt/sona-relay/data/app.new'
scp -q "$work"/Sona-*.zip "$work/manifest.json" server:/opt/sona-relay/data/app.new/
# Swap in one step: a reader sees the old release or the new one, never half of each.
ssh server 'cd /opt/sona-relay/data && rm -rf app.old && { [ -d app ] && mv app app.old || true; } && mv app.new app && rm -rf app.old && du -sh app'
