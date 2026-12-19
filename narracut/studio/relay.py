"""A small relay that lets collaborators of a shared montage sync over the internet.

    python relay.py create          # new project space; prints its key
    python relay.py serve [PORT]    # serve /v1/files on PORT (8790)

/v1/app serves Sona itself (manifest.json and the packages in DATA/app) to anyone
holding a project key, so collaborators install and update without the private repo.

It keeps, per project space, the files Sona shares between machines: every person's
append-only log, the listening lines, the split and the files that define the project.
It never sees audio. Standard library only, so it runs in a bare Python container.
"""

import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

DATA = Path(os.environ.get("SONA_RELAY_DATA", "/data"))
NAMES = re.compile(
    r"(pendientes\.csv|palabras\.json|draft/plan\.json|draft/raw\.json|entrenamiento/[\w .-]{1,120}\.json"
    r"|colaboracion/(reparto\.json|LEEME\.txt"
    r"|[\w .-]{1,80}\.jsonl|[\w .-]{1,80}\.escuchas|[\w .-]{1,160}\.presence\.json))",
    re.UNICODE,
)
LARGEST = 32 * 2**20  # bytes per file
GROWING = (".jsonl", ".escuchas")  # append-only files
SPACE = 512 * 2**20  # bytes per project space
_locks = {}
_lock = threading.Lock()


def space_of(token):
    return DATA / hashlib.sha256(token.encode()).hexdigest()[:32]


def create():
    token = secrets.token_urlsafe(32)
    space_of(token).mkdir(parents=True)
    return token


_digests = {}  # path -> (mtime_ns, size, sha): a listing only reads files that changed


def listing(space):
    out = {}
    for path in sorted(space.rglob("*")):
        name = path.relative_to(space).as_posix()
        if path.is_file() and NAMES.fullmatch(name):
            stat = path.stat()
            known = _digests.get(path)
            if not known or known[:2] != (stat.st_mtime_ns, stat.st_size):
                known = (stat.st_mtime_ns, stat.st_size, hashlib.sha256(path.read_bytes()).hexdigest())
                _digests[path] = known
            out[name] = {"sha": known[2], "size": known[1]}
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "SonaRelay/1"

    def reply(self, code, body=b"", kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, message):
        self.reply(code, json.dumps({"error": message}).encode())

    def known(self):
        """Whether the request carries the key of an existing project space."""
        token = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return bool(re.fullmatch(r"[\w-]{32,128}", token)) and space_of(token).is_dir()

    def app(self, path):
        """The manifest or one package of the current Sona release, streamed."""
        if not self.known():
            return self.fail(401, "Clave de proyecto desconocida.")
        name = path.removeprefix("/v1/app").strip("/") or "manifest.json"
        if not re.fullmatch(r"[\w.-]{1,80}", name):
            return self.fail(404, "No existe.")
        target = DATA / "app" / name
        if not target.is_file():
            return self.fail(404, "No existe.")
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if name.endswith(".json") else "application/octet-stream")
        self.send_header("Content-Length", str(target.stat().st_size))
        self.end_headers()
        with target.open("rb") as f:
            shutil.copyfileobj(f, self.wfile, 1024 * 1024)

    def target(self):
        """(space, name) for this request, or None after replying with the error."""
        auth = self.headers.get("Authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        space = space_of(token) if re.fullmatch(r"[\w-]{32,128}", token) else None
        if space is None or not space.is_dir():
            self.fail(401, "Clave de proyecto desconocida.")
            return None
        path = self.path.split("?", 1)[0]
        if path == "/v1/files":
            return space, None
        name = unquote(path.removeprefix("/v1/files/")) if path.startswith("/v1/files/") else ""
        if not NAMES.fullmatch(name) or ".." in name.split("/"):
            self.fail(404, "Archivo fuera de la colaboración.")
            return None
        return space, name

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/v1/app" or path.startswith("/v1/app/"):
            return self.app(path)
        found = self.target()
        if found is None:
            return
        space, name = found
        if name is None:
            return self.reply(200, json.dumps({"files": listing(space)}).encode())
        path = space / name
        if not path.is_file():
            return self.fail(404, "No existe.")
        self.reply(200, path.read_bytes(), "application/octet-stream")

    def do_PUT(self):
        found = self.target()
        if found is None:
            return
        space, name = found
        if name is None:
            return self.fail(405, "Indica un archivo.")
        size = int(self.headers.get("Content-Length") or -1)
        if not 0 <= size <= LARGEST:
            return self.fail(413, "Archivo demasiado grande.")
        body = self.rfile.read(size)
        with _lock:
            lock = _locks.setdefault(space, threading.Lock())
        with lock:
            path = space / name
            old = path.read_bytes() if path.is_file() else b""
            # A log only grows: a copy that is not an extension of the stored one is
            # refused, so no machine can overwrite somebody else's history.
            if self.command == "POST":  # append: the client says how much it saw
                if not name.endswith(GROWING) or self.headers.get("X-Append-At") != str(len(old)):
                    return self.fail(409, "El archivo cambió en el servidor; vuelve a leerlo.")
                body = old + body
            if name.endswith(GROWING) and not body.startswith(old):
                return self.fail(409, "El registro del servidor tiene cambios que este equipo no tiene.")
            used = sum(f["size"] for f in listing(space).values()) - len(old)
            if used + len(body) > SPACE:
                return self.fail(413, "El proyecto ocupa demasiado en el servidor.")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".partial")
            tmp.write_bytes(body)
            os.replace(tmp, path)
        self.reply(204)

    do_POST = do_PUT

    def log_message(self, fmt, *args):  # one line per request, without the key
        sys.stderr.write("%s %s\n" % (self.command, self.path.split("?", 1)[0]))


def serve(port=8790):
    DATA.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["create"]:
        print(create())
    elif sys.argv[1:2] == ["serve"]:
        serve(int(sys.argv[2]) if len(sys.argv) > 2 else 8790)
    else:
        raise SystemExit(__doc__)
