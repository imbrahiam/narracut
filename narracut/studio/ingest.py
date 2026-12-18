"""Local media tools for Sona. Imports only write inside a fresh project folder."""

import http.client
import ipaddress
import json
import os
import re
import shutil
import socket
import sqlite3
import ssl
import struct
import subprocess
import tempfile
import unicodedata
import uuid
import zipfile
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

import numpy as np
import soundfile as sf

from .engine import Project, source_revision

AUDIO = {
    ".wav",
    ".wave",
    ".flac",
    ".mp3",
    ".aif",
    ".aiff",
    ".ogg",
    ".opus",
    ".caf",
    ".au",
    ".w64",
}
MEDIA = AUDIO | {
    ".m4a",
    ".aac",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".wma",
    ".m4b",
    ".ac3",
}
AUDACITY = {".aup3", ".aup4"}
SUPPORTED = MEDIA | AUDACITY | {".zip"}
ROOT = Path.home() / "Music" / "Sona"
CHUNK = 1024 * 1024
RESERVE = 512 * CHUNK


def spec(name, description, fields):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "deferLoading": False,
        "inputSchema": {
            "type": "object",
            "properties": {
                k: {"type": "string", "description": v} for k, v in fields.items()
            },
            "additionalProperties": False,
            "required": list(fields),
        },
    }


TOOLS = [
    spec(
        "buscar_audio",
        "Busca por nombre de archivo en las carpetas locales accesibles. Devuelve identificadores para preparar proyectos.",
        {
            "consulta": "Parte del nombre o extensión. No uses comodines.",
            "carpeta": "Directorio local o cadena vacía para buscar en el equipo y discos montados.",
        },
    ),
    spec(
        "preparar_proyecto",
        "Copia o descarga la fuente, extrae el audio de ZIP, Audacity o vídeo, crea copias de trabajo y proyectos Sona editables. Devuelve botones en Sona. No corta ni publica.",
        {
            "fuente": "Identificador de buscar_audio, ruta literal del usuario o enlace HTTPS directo del usuario.",
            "nombre": "Nombre para la nueva carpeta o cadena vacía.",
            "ajuste": "original para conservar niveles o normalizar para ajustar el pico a -1 dBFS solo si lo piden.",
        },
    ),
]


def filename(name):
    path = Path(name)
    return (
        clean(path.stem) + path.suffix.lower()
        if path.suffix.lower() in SUPPORTED
        else clean(name)
    )


def clean(name):
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:96].rstrip(" .")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", text):
        text = "_" + text
    return text or "Audio"


def check(stop):
    if stop.is_set():
        raise InterruptedError("Operación detenida.")


def room(folder, needed=0):
    free = shutil.disk_usage(folder).free - RESERVE
    if needed > free:
        raise ValueError("No hay espacio suficiente para completar el proyecto.")
    return free


def stream_copy(reader, dest, size, stop, progress):
    limit = room(dest.parent, size or 0)
    total = 0
    with dest.open("xb") as writer:
        while True:
            check(stop)
            block = reader.read(CHUNK)
            if not block:
                break
            total += len(block)
            if total > limit:
                raise ValueError("Archivo demasiado grande para el espacio disponible.")
            writer.write(block)
            progress(total, size)
    if not total or size is not None and total != size:
        raise ValueError("Archivo vacío o incompleto.")


def public_connection(url):
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.port not in (None, 443)
    ):
        raise ValueError("Se necesita un enlace HTTPS público y directo.")
    host = parts.hostname.encode("idna").decode()
    # Pin the peer to a validated address, retaining TLS hostname verification.
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    for *_, addr in addresses:
        ip = ipaddress.ip_address(addr[0])
        if not ip.is_global or ip.is_multicast:
            raise ValueError("La dirección no es pública.")
    conn = http.client.HTTPSConnection(
        host, timeout=15, context=ssl.create_default_context()
    )
    for *_, addr in addresses:
        try:
            conn._create_connection = lambda *args, peer=addr[0], **kw: (
                socket.create_connection((peer, 443), timeout=15)
            )
            conn.connect()
            return conn
        except OSError:
            conn.close()
    raise ValueError("No se pudo conectar con el servidor de descarga.")


def download(url, folder, stop, progress):
    for _ in range(6):
        check(stop)
        conn = public_connection(url)
        try:
            parts = urlsplit(url)
            # Encode Unicode filenames while preserving signed and escaped URLs.
            target = (parts.path or "/") + ("?" + parts.query if parts.query else "")
            conn.request(
                "GET",
                quote(target, safe="/?:@!$&'()*+,;=-._~%[]"),
                headers={"User-Agent": "Sona/1"},
            )
            with conn.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308) and response.getheader(
                    "Location"
                ):
                    url = urljoin(url, response.getheader("Location"))
                    continue
                if (
                    response.status != 200
                    or response.headers.get_content_type() == "text/html"
                ):
                    raise ValueError(
                        "El enlace no entregó un archivo. Usa una descarga directa sin inicio de sesión."
                    )
                name = response.headers.get_filename() or unquote(
                    parts.path.split("/")[-1]
                )
                path = folder / filename(name or "Descarga")
                if path.suffix.lower() not in SUPPORTED:
                    path = path.with_suffix(".media")
                length = response.getheader("Content-Length")
                stream_copy(
                    response, path, int(length) if length else None, stop, progress
                )
                return path
        finally:
            conn.close()
    raise ValueError("Demasiadas redirecciones en la descarga.")


def sources(path, folder, stop, progress):
    if not zipfile.is_zipfile(path):
        yield path
        return
    folder.mkdir()
    with zipfile.ZipFile(path) as z:
        items = [
            i
            for i in z.infolist()
            if not i.is_dir()
            and Path(i.filename).suffix.lower() in MEDIA | AUDACITY
            and not Path(i.filename).name.startswith("._")
            and "__MACOSX" not in i.filename
        ]
        if not items or len(items) > 100 or any(i.flag_bits & 1 for i in items):
            raise ValueError(
                "Usa un ZIP sin contraseña con entre 1 y 100 fuentes de audio compatibles."
            )
        if any(i.filename.lower().endswith(("-wal", "-journal")) for i in z.infolist()):
            raise ValueError("Guarda y cierra Audacity antes de comprimir el proyecto.")
        room(folder, sum(i.file_size for i in items))
        for n, item in enumerate(items, 1):
            # Flatten member names. Neither paths nor symlinks are extracted.
            dest = folder / f"{n:02}-{filename(Path(item.filename).name)}"
            with z.open(item) as reader:
                stream_copy(reader, dest, item.file_size, stop, progress)
            yield dest


def decode(path, out, stop):
    import imageio_ffmpeg

    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "wav,flac,aiff,mp3,ogg,caf,aac,ac3,mov,matroska,webm,asf,w64",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-map_metadata",
        "-1",
        # Preserve mono levels and channel count. Only downmix surround inputs.
        "-af",
        "aformat=channel_layouts=mono|stereo",
        "-c:a",
        "pcm_f32le",
        "-rf64",
        "auto",
        "-n",
        str(out),
    ]
    with subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        try:
            while proc.poll() is None:
                if stop.wait(0.15):
                    check(stop)
                room(out.parent)
        finally:
            if proc.poll() is None:
                proc.kill()
    if proc.returncode:
        raise ValueError(
            "No se pudo extraer audio del archivo. Comprueba el formato y la descarga."
        )
    return out


def audio_sources(path, folder, stop, report):
    with path.open("rb") as f:
        magic = f.read(16)
    if path.suffix.lower() in AUDACITY or magic.startswith(b"SQLite format 3"):
        from narracut.audio.audacity import render_tracks

        report("Extrayendo pistas de Audacity")
        yield from render_tracks(
            path,
            folder,
            lambda: check(stop),
            lambda i, n, t: report(f"Extrayendo pista {i}", n, t),
        )
        return
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        info = None
    if info and info.channels in (1, 2):
        yield path
    else:
        report("Extrayendo audio con FFmpeg")
        decoded = decode(path, folder / "Audio.wav", stop)
        yield decoded


def optimize(path, folder, normal, stop, report):
    info = sf.info(path)
    if (
        not 0 < info.frames
        or not 8000 <= info.samplerate <= 384000
        or info.channels not in (1, 2)
    ):
        raise ValueError("Formato de audio incompatible con el editor.")
    peak = 0

    def blocks():
        for block in sf.blocks(path, blocksize=131072, dtype="float32"):
            check(stop)
            if not np.isfinite(block).all():
                raise ValueError("Muestras de audio inválidas.")
            yield block

    if normal:
        report("Midiendo pico")
        for block in blocks():
            peak = max(peak, float(np.abs(block).max()))
    gain = 10 ** (-1 / 20) / peak if peak else 1
    # Preserve high-resolution and floating-point sources without requantizing.
    if not normal and info.subtype in ("FLOAT", "DOUBLE", "PCM_32"):
        return path, gain
    if not normal and info.format == "FLAC":
        return path, gain
    dest = folder / "Edición.flac"
    depth = "PCM_16" if not normal and info.subtype == "PCM_16" else "PCM_24"
    room(folder, info.frames * info.channels * (2 if depth == "PCM_16" else 3))
    use_source = False
    with sf.SoundFile(dest, "x", info.samplerate, info.channels, subtype=depth) as f:
        written = 0
        for block in blocks():
            # Lossy codecs can decode above full scale. Never clamp such peaks
            # by converting to integer FLAC when the user requested original levels.
            if not normal and (block.min() < -1 or block.max() >= 1):
                use_source = True
                break
            f.write(block * gain)
            written += len(block)
            report("Preparando FLAC", written, info.frames)
    if use_source:
        dest.unlink()
        return path, gain
    if sf.info(dest).frames != info.frames:
        raise ValueError("Duración incorrecta en la copia de trabajo.")
    return dest, gain


def prepare(source, name, normal, stop, report, root=None):
    root = root or ROOT
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(
        tempfile.mkdtemp(
            prefix=clean(
                name or (source.stem if isinstance(source, Path) else "Descarga")
            )
            + " · ",
            dir=root,
        )
    )
    projects = []
    try:
        originals = folder / "Originales"
        originals.mkdir()
        if isinstance(source, Path):
            if not source.is_file() or source.suffix.lower() not in SUPPORTED:
                raise ValueError(
                    "Selecciona una fuente de audio, vídeo, ZIP o Audacity compatible."
                )
            if source.suffix.lower() in AUDACITY and any(
                Path(str(source) + ext).exists() for ext in ("-wal", "-journal")
            ):
                raise ValueError("Guarda y cierra el proyecto de Audacity primero.")
            report("Copiando original")
            before = source_revision(source)
            path = originals / filename(source.name)
            with source.open("rb") as f:
                stream_copy(
                    f,
                    path,
                    source.stat().st_size,
                    stop,
                    lambda n, t: report("Copiando original", n, t),
                )
            if source_revision(source) != before:
                raise ValueError("La fuente cambió durante la copia.")
        else:
            report("Descargando archivo")
            path = download(
                source,
                originals,
                stop,
                lambda n, t: report("Descargando archivo", n, t),
            )
        extracted = folder / "Extraídos"
        for i, entry in enumerate(
            sources(
                path,
                extracted,
                stop,
                lambda n, t: report("Descomprimiendo", n, t),
            ),
            1,
        ):
            check(stop)
            work = folder / f"{i:02} {clean(entry.stem)}"
            work.mkdir()
            keep_entry = False
            for j, audio in enumerate(audio_sources(entry, work, stop, report), 1):
                check(stop)
                target = work if j == 1 else work / f"Pista {j}"
                target.mkdir(exist_ok=True)
                src, gain = optimize(audio, target, normal, stop, report)
                label = clean(name if name and i == 1 else entry.stem)
                if j > 1:
                    label += f" · {j}"
                session = target / (label + ".ncut")
                project = Project(src, session=session)
                project.commit(project.spans, {})
                keep_entry |= src == entry
                # A normalized extraction already has an editable FLAC. Keep
                # the original source/archive, release only generated scratch WAVs.
                if audio != entry and audio != src and audio.is_relative_to(work):
                    audio.unlink()
                projects.append(
                    {
                        "name": label,
                        "path": str(session),
                        "seconds": round(project.total / project.rate, 3),
                        "rate": project.rate,
                        "gain": gain,
                    }
                )
            if entry.parent == extracted and not keep_entry:
                entry.unlink()
        if extracted.is_dir() and not any(extracted.iterdir()):
            extracted.rmdir()
        if not projects:
            raise ValueError("No se encontraron pistas de audio.")
        check(stop)
        (folder / "proyectos.json").write_text(
            json.dumps(projects, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return folder, projects
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def fold(value):
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", value.casefold())
        if not unicodedata.combining(c)
    )


def roots():
    yield Path.home()
    if os.name == "nt":
        yield from (Path(s) for s in os.listdrives())
    else:
        if Path("/Volumes").is_dir():
            yield from (
                v
                for v in Path("/Volumes").iterdir()
                if v.is_dir() and not v.is_symlink()
            )
        yield Path("/")


def search(query, folder, stop, report):
    words = re.findall(r"[^\W_]+", fold(query))
    if not words:
        raise ValueError("Indica un nombre o una extensión.")
    omit = {
        "node_modules",
        "__pycache__",
        "proc",
        "sys",
        "dev",
        "System",
        "cores",
        "private",
        "$RECYCLE.BIN",
        "Windows",
        "Program Files",
        "System Volume Information",
    }
    extensions = tuple(SUPPORTED)
    targets = [Path(folder).expanduser()] if folder else list(roots())
    seen = set()
    found = []
    for target in targets:
        if not target.is_absolute() or not target.is_dir():
            if folder:
                raise ValueError("No se encontró la carpeta indicada.")
            continue
        report("Buscando archivos de audio")
        for base, dirs, files in os.walk(target):
            check(stop)
            dirs[:] = sorted(
                (
                    s
                    for s in dirs
                    if s not in omit
                    and not s.startswith(".")
                    and not (s == "Library" and not folder)
                    and Path(base, s) not in seen
                ),
                key=lambda s: s not in ("Downloads", "Music", "Documents", "Desktop"),
            )
            for f in files:
                if f.startswith(".") or not f.lower().endswith(extensions):
                    continue
                label = fold(f)
                if not all(word in label for word in words):
                    continue
                path = Path(base, f)
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    found.append((path, path.stat().st_size))
                except OSError:
                    continue
                if len(found) >= 30:
                    return found
        seen.add(target)
    return found


class MediaTools:
    def __init__(self):
        self.text = ""
        self.files = {}
        self.projects = {}
        self.urls = set()

    def message(self, text):
        self.urls.update(re.findall(r'https://[^\s<>"\x60]+', text))
        self.urls.update(u.rstrip(".,;)") for u in list(self.urls))
        self.text = text

    def run(self, tool, args, notify, stop):
        try:
            return self._run(tool, args, notify, stop)
        except InterruptedError:
            raise
        except (
            sqlite3.Error,
            struct.error,
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            http.client.HTTPException,
            OSError,
            RuntimeError,
            LookupError,
            AttributeError,
            TypeError,
            OverflowError,
        ) as exc:
            raise ValueError(
                "No se pudo procesar la fuente. Comprueba el formato, los permisos y el espacio libre."
            ) from exc

    def _run(self, tool, args, notify, stop):
        last = None

        def report(label, n=None, total=None):
            nonlocal last
            check(stop)
            value = (
                label
                if n is None
                else (
                    f"{label} · {int(100 * n / total)} %"
                    if total
                    else f"{label} · {n // CHUNK} MB"
                )
            )
            if value != last:
                notify("operation", value)
                last = value

        check(stop)
        if tool == "buscar_audio":
            rows = []
            for path, size in search(args["consulta"], args["carpeta"], stop, report):
                token = uuid.uuid4().hex[:10]
                self.files[token] = path
                rows.append(
                    {
                        "id": token,
                        "nombre": path.name,
                        "carpeta": path.parent.name,
                        "bytes": size,
                    }
                )
            notify("matches", [{**r, "path": str(self.files[r["id"]])} for r in rows])
            return {"resultados": rows, "limite": 30}
        if tool != "preparar_proyecto":
            raise ValueError("Herramienta no disponible.")
        key = args["fuente"]
        if key in self.files:
            source = self.files[key]
        elif key in self.urls:
            source = key
        elif key and key in self.text and Path(key).expanduser().is_absolute():
            source = Path(key).expanduser()
        else:
            raise ValueError(
                "Usa un identificador de búsqueda, una ruta indicada por el usuario o su enlace HTTPS directo."
            )
        if args["ajuste"] not in ("original", "normalizar"):
            raise ValueError("Ajuste de audio no válido.")
        folder, projects = prepare(
            source, args["nombre"], args["ajuste"] == "normalizar", stop, report
        )
        for row in projects:
            token = uuid.uuid4().hex
            self.projects[token] = Path(row["path"])
            row["id"] = token
        notify("projects", projects)
        return {
            "carpeta": folder.name,
            "proyectos": [
                {k: v for k, v in row.items() if k not in ("path", "id")}
                for row in projects
            ],
        }
