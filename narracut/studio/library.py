"""Recent project paths. Opening the library never reads audio."""

import json
from pathlib import Path
from time import time

EXAMPLE = Path(__file__).resolve().parents[2] / "work/learning/repairs-04/automatic-04"


def recent(home):
    try:
        rows = json.loads((home / "library.json").read_text(encoding="utf8"))
        if isinstance(rows, list):
            return [
                r
                for r in rows
                if isinstance(r, dict)
                and isinstance(r.get("path"), str)
                and isinstance(r.get("name"), str)
            ]
    except (OSError, ValueError):
        pass
    if (EXAMPLE / "draft/plan.json").is_file():
        return [{"path": str(EXAMPLE), "name": "Jungle Juice · 04", "at": None}]
    return []


def update(home, path, name=None):
    return update_many(home, [(path, name)])


def update_many(home, entries):
    """Publish a whole import atomically, preserving the order shown in chat."""
    seen = set()
    rows = []
    now = int(time() * 1000)
    for path, name in entries:
        path = str(path)
        if path in seen:
            continue
        seen.add(path)
        if name:
            rows.append(
                {
                    "path": path,
                    "name": "Jungle Juice · 04" if path == str(EXAMPLE) else name,
                    "at": now,
                }
            )
        if len(rows) == 50:
            break
    rows.extend(r for r in recent(home) if r["path"] not in seen)
    home.mkdir(parents=True, exist_ok=True)
    tmp = home / "library.tmp"
    tmp.write_text(json.dumps(rows[:50]), encoding="utf8")
    tmp.replace(home / "library.json")
    return rows[:50]
