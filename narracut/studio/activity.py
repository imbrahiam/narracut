"""Best-effort local progress for Sona and command-line audio workers."""

import hashlib
import json
import os
import time
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from pathlib import Path
from uuid import uuid4

ROOT = Path.home() / ".narracut" / "studio" / "activity"
_current = ContextVar("activity", default=None)


def folder(source):
    path = Path(source).resolve()
    stat = path.stat()
    key = (os.path.normcase(str(path)), stat.st_size, stat.st_mtime_ns)
    return ROOT / hashlib.sha256(repr(key).encode()).hexdigest()


def identify(source, sha):
    try:
        directory = folder(source)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "digest").write_text(sha, encoding="utf-8")
    except OSError:
        pass


def progress(done, total):
    emit = _current.get()
    if emit and total:
        emit("running", min(99, int(100 * done / total)))


def track(stage, source_arg="source"):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            try:
                source = signature(fn).bind(*args, **kwargs).arguments[source_arg]
                if source_arg == "job":
                    source = json.loads((source / "review.json").read_text(encoding="utf-8"))["source"]
                if source_arg == "folder":
                    digest = json.loads((source / "encoder.json").read_text(encoding="utf-8"))["source"]
                    if (
                        not isinstance(digest, str)
                        or len(digest) != 64
                        or not all(c in "0123456789abcdef" for c in digest)
                    ):
                        raise ValueError("Invalid source hash")
                    directory = ROOT / digest
                else:
                    directory = folder(source)
                path = directory / f"{os.getpid()}-{uuid4().hex}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
            except (OSError, KeyError, TypeError, ValueError):
                return fn(*args, **kwargs)

            last = 0

            def emit(status, pct=None):
                nonlocal last
                now = time.monotonic()
                if status == "running" and now - last < 0.35:
                    return
                last = now
                record = {
                    "stage": stage,
                    "status": status,
                    "pct": pct,
                    "updated": time.time(),
                }
                try:
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(record), encoding="utf-8")
                    temp.replace(path)
                except OSError:
                    pass

            emit("running")
            token = _current.set(emit)
            try:
                result = fn(*args, **kwargs)
            except BaseException:
                emit("error")
                raise
            else:
                emit("done", 100)
                return result
            finally:
                _current.reset(token)

        return wrapped

    return decorate


def tasks(source, since, sha=None):
    try:
        directory = folder(source)
        paths = list(directory.glob("*.json"))
        if not sha and (directory / "digest").is_file():
            sha = (directory / "digest").read_text(encoding="utf-8")
        if (
            isinstance(sha, str)
            and len(sha) == 64
            and all(c in "0123456789abcdef" for c in sha)
        ):
            paths.extend((ROOT / sha).glob("*.json"))
    except OSError:
        return {}
    result = {}
    for path in paths:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            age = time.time() - row["updated"]
            if row["status"] == "running" and age > 120:
                row["status"] = "stale"
            if age > 86400:
                path.unlink(missing_ok=True)
            elif row["status"] == "running" or row["updated"] >= since:
                result[path.stem] = row
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return result
