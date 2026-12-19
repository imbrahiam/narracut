"""Keep a shared montage in step with the other machines through a relay (relay.py).

Sona already merges whatever lands in `colaboracion/`; this only moves those files.
Each machine keeps `sincronizar.json` at the project root (never synced):
{"url": "https://sona.example.com", "token": "...", "host": true}. The host is the
machine that prepared the montage: it publishes the files that define the project
(queue, plan, words, split); the others download them.

- Logs (`colaboracion/*.jsonl`) only grow: the longer copy wins in either direction,
  and two copies that are not extensions of each other are left alone and reported.
- Listening lines: each machine uploads its own and downloads everyone else's.
"""

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import collab

CONFIG = "sincronizar.json"
PROJECT = ("pendientes.csv", "palabras.json", "draft/plan.json", "draft/raw.json",
           "colaboracion/reparto.json", "colaboracion/LEEME.txt")
RAW = "draft/raw.json"  # shared without the raw's path: each machine locates its own copy
TRAINING = "entrenamiento"  # final montages, gathered from every machine to retrain
DEFINING = ("pendientes.csv", "palabras.json", "draft/plan.json")  # change the project's key
INTERVAL = 3  # seconds between syncs while a project is open
GROWING = (".jsonl", ".escuchas")  # append-only: change logs and shared Astra verdicts


def read_config(root):
    try:
        data = json.loads((Path(root) / CONFIG).read_text(encoding="utf-8"))
        if data.get("url") and data.get("token"):
            return data
    except (OSError, ValueError):
        pass
    return None


def parse_code(code):
    """An invitation is the relay's address with the project key after #."""
    url, _, token = code.strip().partition("#")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname or len(token) < 32:
        raise ValueError("Pega el código completo, como https://sona.brahiam.com#clave.")
    return url.rstrip("/"), token


def invitation(config):
    return f"{config['url']}#{config['token']}"


def write_config(root, url, token, host):
    path = Path(root) / CONFIG
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"url": url, "token": token, "host": host}), encoding="utf-8")
    os.replace(tmp, path)


class Relay:
    def __init__(self, url, token, timeout=15):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def call(self, method, name=None, body=None):
        path = "/v1/files" + ("/" + urllib.parse.quote(name, safe="/") if name else "")
        req = urllib.request.Request(self.url + path, data=body, method=method,
                                     headers={"Authorization": "Bearer " + self.token})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as reply:
                return reply.read()
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read(2000))["error"]
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {exc.code}"
            raise SyncError(message, exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SyncError(f"Sin conexión con el servidor de colaboración ({exc}).") from exc

    def files(self):
        return json.loads(self.call("GET"))["files"]

    def get(self, name):
        return self.call("GET", name)

    def put(self, name, body):
        self.call("PUT", name, body)

    def append(self, name, at, tail):
        """Add `tail` to a growing file the server holds `at` bytes of."""
        path = "/v1/files/" + urllib.parse.quote(name, safe="/")
        req = urllib.request.Request(self.url + path, data=tail, method="POST",
                                     headers={"Authorization": "Bearer " + self.token,
                                              "X-Append-At": str(at)})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as reply:
                reply.read()
        except urllib.error.HTTPError as exc:
            raise SyncError(f"HTTP {exc.code}", exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SyncError(f"Sin conexión con el servidor de colaboración ({exc}).") from exc


class SyncError(OSError):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def shared_raw(body):
    """raw.json as the relay keeps it: the digest that identifies the raw, not where it is."""
    data = json.loads(body)
    data["source"] = Path(data.get("source", "")).name
    return json.dumps(data, indent=2).encode()


def local_files(root):
    out = {name for name in PROJECT if (root / name).is_file()}
    if (root / TRAINING).is_dir():
        out |= {f"{TRAINING}/{p.name}" for p in (root / TRAINING).glob("*.json")}
    folder = root / collab.FOLDER
    if folder.is_dir():
        for path in folder.iterdir():
            if path.is_file() and (path.suffix in GROWING or path.name.endswith(collab.PRESENCE_SUFFIX)):
                out.add(f"{collab.FOLDER}/{path.name}")
    return out


def digest(body):
    return hashlib.sha256(body).hexdigest()


def store(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".sync")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def step(root, config, relay=None, device=None):
    """One exchange with the relay. Returns what moved, which project-defining files
    changed here (the project must be reopened) and the logs that disagree."""
    root = Path(root)
    relay = relay or Relay(config["url"], config["token"])
    own_line = f".{collab.slug(device or collab.device_name())}{collab.PRESENCE_SUFFIX}"
    remote = relay.files()
    done = {"up": [], "down": [], "conflicts": [], "changed": []}
    for name in sorted(local_files(root) | set(remote)):
        path = root / name
        mine = path.read_bytes() if path.is_file() else None
        theirs = remote.get(name)
        if name == RAW:
            # The host shares it without its own path; a machine that has one keeps it.
            if config.get("host") and mine is not None:
                body = shared_raw(mine)
                if not theirs or digest(body) != theirs["sha"]:
                    relay.put(name, body)
                    done["up"].append(name)
            elif mine is None and theirs is not None:
                store(path, relay.get(name))
                done["down"].append(name)
            continue
        if name.startswith(TRAINING + "/"):
            # Snapshots never change once written: whoever lacks one gets it.
            if mine is not None and theirs is None:
                relay.put(name, mine)
                done["up"].append(name)
            elif mine is None and theirs is not None:
                store(path, relay.get(name))
                done["down"].append(name)
            continue
        if mine is not None and theirs and digest(mine) == theirs["sha"]:
            continue
        if name.endswith(GROWING):
            if theirs is None or (mine is not None and len(mine) > theirs["size"]):
                try:
                    at = theirs["size"] if theirs else 0
                    if at and digest(mine[:at]) == theirs["sha"]:
                        relay.append(name, at, mine[at:])  # only what was added here
                    else:
                        relay.put(name, mine)
                    done["up"].append(name)
                except SyncError as exc:
                    if exc.code != 409:
                        raise
                    done["conflicts"].append(name)
                continue
            body = relay.get(name)
            if mine is None or body.startswith(mine):
                store(path, body)
                done["down"].append(name)
            else:
                done["conflicts"].append(name)
        elif name.endswith(collab.PRESENCE_SUFFIX):
            if name.endswith(own_line):
                if mine is not None:
                    relay.put(name, mine)
                    done["up"].append(name)
            elif theirs is not None:
                store(path, relay.get(name))
                done["down"].append(name)
        elif config.get("host"):
            if mine is not None:
                relay.put(name, mine)
                done["up"].append(name)
        elif theirs is not None:
            store(path, relay.get(name))
            done["down"].append(name)
            if name in DEFINING:
                done["changed"].append(name)
    return done


def join(root, code):
    """Fetch the project's shared files once and remember the relay for this machine."""
    url, token = parse_code(code)
    config = {"url": url, "token": token, "host": False}
    done = step(root, config)
    write_config(root, url, token, False)
    return done


if __name__ == "__main__":
    import sys
    import time

    target = Path(sys.argv[1])
    settings = read_config(target)
    if settings is None:
        raise SystemExit(f"Falta {CONFIG} en {target}")
    while True:
        moved = step(target, settings)
        if any(moved.values()):
            print(time.strftime("%H:%M:%S"), moved, flush=True)
        time.sleep(INTERVAL)
