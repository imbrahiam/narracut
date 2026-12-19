"""Read saved Audacity 4 SQLite projects without modifying them."""

import argparse
import json
import sqlite3
import struct
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement

import numpy as np
import soundfile as sf

from narracut import digest


def project(db):
    (
        dictionary,
        doc,
    ) = db.execute("SELECT dict,doc FROM project WHERE id=1").fetchone()
    encoding = {1: "utf-8", 2: "utf-16-le", 4: "utf-32-le"}[dictionary[1]]
    names = {}
    i = 2
    while i < len(dictionary):
        op, key, n = struct.unpack_from("<BHH", dictionary, i)
        if op != 15:
            raise ValueError("Unsupported dictionary")
        names[key] = dictionary[i + 5 : i + 5 + n].decode(encoding)
        i += 5 + n
    root = Element("document")
    stack = [root]
    pos = 0

    def take(fmt):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, doc, pos)[0]
        pos += struct.calcsize("<" + fmt)
        return value

    while pos < len(doc):
        op = take("B")
        if op in (11, 12):
            size = take("I")
            pos += size
            continue
        key = names[take("H")]
        if op == 1:
            stack.append(SubElement(stack[-1], key))
        elif op == 2:
            if len(stack) < 2 or stack.pop().tag != key:
                raise ValueError("Invalid closing tag")
        elif op in (3, 16):
            n = take("I")
            if op == 3:
                stack[-1].attrib[key] = doc[pos : pos + n].decode(encoding)
            pos += n
        elif op in (4, 5, 6, 7, 8, 9, 10):
            stack[-1].attrib[key] = take(
                {4: "i", 5: "?", 6: "i", 7: "q", 8: "I", 9: "fi", 10: "di"}[op]
            )
        else:
            raise ValueError(f"Unsupported field {op} at {pos}")
    if len(stack) != 1 or len(root) != 1 or root[0].tag != "project" or pos != len(doc):
        raise ValueError("Incomplete project")
    return root[0]


def clips(track, rate, sequence=0):
    attrs = track.attrib
    if (
        attrs["rate"] != rate
        or attrs["pan"] != 0
        or attrs["gain"] != 1
        or attrs["mute"]
        or track.findall("effects/*")
        or track.findall("waveclip/waveclip")
    ):
        raise ValueError("Unsupported rate, active processing or nested clips")
    result = []
    for clip in track.findall("waveclip"):
        a = clip.attrib
        if (
            a.get("centShift", 0)
            or a.get("clipStretchRatio", 1) != 1
            or any(pt.attrib["val"] != 1 for pt in clip.iter("controlpoint"))
        ):
            raise ValueError("Pitch, stretch or envelope requires Audacity")
        sequences = clip.findall("sequence")
        if not 1 <= len(sequences) <= 2 or sequence >= len(sequences):
            raise ValueError("Disposición de canales no compatible.")
        seq = sequences[sequence]
        blocks = []
        pos = 0
        for node in seq.findall("waveblock"):
            block = node.attrib
            if block["start"] != pos or block["length"] <= 0:
                raise ValueError("Gap or overlap in sample sequence")
            blocks.append((block["blockid"], block["length"]))
            pos += block["length"]
        left = round(a.get("trimLeft", 0) * rate)
        end = pos - round(a.get("trimRight", 0) * rate)
        start = round(a["offset"] * rate) + left
        if pos != seq.attrib["numsamples"] or not 0 <= left < end <= pos or start < 0:
            raise ValueError("Invalid clip length or trim")
        result.append((start, left, end, a.get("name", ""), blocks))
    return sorted(result)


def channel(db, blocks, left, end):
    pos = 0
    for key, n in blocks:
        row = db.execute(
            "SELECT sampleformat,samples FROM sampleblocks WHERE blockid=?", (key,)
        ).fetchone()
        if row is None or row[0] != 262159 or len(row[1]) != 4 * n:
            raise ValueError(f"Missing or unsupported float block {key}")
        if pos < end and pos + n > left:
            x = np.frombuffer(row[1], dtype="<f4")[max(0, left - pos) : end - pos]
            if not np.isfinite(x).all():
                raise ValueError("Non-finite audio")
            yield x
        pos += n


def render_tracks(source, folder, check, progress=lambda i, n, t: None):
    """Render simple saved tracks individually, preserving offsets and float samples."""
    import shutil
    from contextlib import closing

    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 128 * 1024 * 1024)
        if db.execute("SELECT count(*) FROM autosave").fetchone()[0]:
            raise ValueError(
                "Recupera y guarda el proyecto desde Audacity antes de importarlo."
            )
        root = project(db)
        if root.findall("effects/*"):
            raise ValueError("Exporta desde Audacity para conservar los efectos.")
        tracks = iter(root.findall("wavetrack"))
        for i, track in enumerate(tracks, 1):
            check()
            rate = int(track.attrib["rate"])
            if not 8000 <= rate <= 384000:
                raise ValueError("Frecuencia de Audacity no compatible.")
            groups = [clips(track, rate)]
            if any(len(c.findall("sequence")) == 2 for c in track.findall("waveclip")):
                groups.append(clips(track, rate, 1))
            elif track.attrib.get("linked"):
                other = next(tracks, None)
                if (
                    other is None
                    or other.attrib.get("channel") != 1
                    or track.attrib.get("channel") != 0
                ):
                    raise ValueError("Par estéreo de Audacity incompleto.")
                groups.append(clips(other, rate))
            if not any(groups):
                continue
            if len(groups) == 2 and [c[:3] for c in groups[0]] != [
                c[:3] for c in groups[1]
            ]:
                raise ValueError("Canales de Audacity desalineados.")
            target = folder / f"Pista {i:02}.wav"
            frames = max(a + end - left for a, left, end, _, _ in groups[0])
            if (
                frames * len(groups) * 4
                > shutil.disk_usage(folder).free - 512 * 1024**2
            ):
                raise ValueError("No hay espacio para extraer la pista.")
            with sf.SoundFile(
                target, "x", rate, len(groups), format="RF64", subtype="FLOAT"
            ) as out:
                for pair in zip(*groups, strict=True):
                    start, left, end = pair[0][:3]
                    if start < out.tell():
                        raise ValueError(
                            "Exporta los clips superpuestos desde Audacity."
                        )
                    while out.tell() < start:
                        check()
                        out.write(
                            np.zeros(
                                (min(rate, start - out.tell()), len(groups)),
                                dtype="float32",
                            )
                        )
                    for chunk in zip(
                        *(channel(db, c[4], left, end) for c in pair), strict=True
                    ):
                        check()
                        out.write(np.column_stack(chunk))
                        progress(i, out.tell(), frames)
                    if out.tell() != start + end - left:
                        raise ValueError("Pista incompleta.")
            yield target


def extract(source, out):
    from contextlib import closing

    if any(Path(str(source) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("Use a closed, saved project")
    sha = digest(source)
    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        if db.execute("SELECT count(*) FROM autosave").fetchone()[0]:
            raise ValueError("Recover autosave in Audacity first")
        root = project(db)
        tracks = root.findall("wavetrack")
        rate = int(root.attrib["rate"])
        if (
            len(tracks) != 2
            or [t.attrib["channel"] for t in tracks] != [0, 1]
            or not tracks[0].attrib["linked"]
            or root.findall("effects/*")
            or rate != 48000
        ):
            raise ValueError("Expected one linked stereo track at 48 kHz")
        if any(
            len(c.findall("sequence")) != 1
            for t in tracks
            for c in t.findall("waveclip")
        ):
            raise ValueError("Expected separate channels")
        l, r = [clips(t, rate) for t in tracks]
        if not l or [c[:4] for c in l] != [c[:4] for c in r]:
            raise ValueError("Incompatible channel layout")
        out.mkdir(parents=True)
        full = out / "original.wav"
        edit = out / "input.wav"
        peak = 0
        timeline = []
        with sf.SoundFile(full, "x", rate, 2, subtype="FLOAT", format="RF64") as wav:
            for (start, left, end, name, lb), (_, _, _, _, rb) in zip(
                l, r, strict=True
            ):
                if start < wav.tell():
                    raise ValueError("Overlapping clips require Audacity")
                while wav.tell() < start:
                    wav.write(
                        np.zeros((min(rate, start - wav.tell()), 2), dtype="float32")
                    )
                for a, b in zip(
                    channel(db, lb, left, end), channel(db, rb, left, end), strict=True
                ):
                    x = np.column_stack((a, b))
                    peak = max(peak, float(np.max(np.abs(x))))
                    wav.write(x)
                if wav.tell() != start + end - left:
                    raise ValueError("Clip length mismatch")
                timeline.append(
                    {
                        "name": name,
                        "start": start,
                        "end": wav.tell(),
                        "trim_left": left,
                        "trim_right": sum(n for _, n in lb) - end,
                        "blocks_l": lb,
                        "blocks_r": rb,
                    }
                )
        if digest(source) != sha or sf.info(full).frames != timeline[-1]["end"]:
            raise ValueError("Project or output changed")
        gain = min(1, 0.95 / max(peak, 1e-12))
        with sf.SoundFile(
            edit,
            "x",
            rate,
            2,
            subtype="PCM_16",
            format="RF64" if sf.info(full).frames * 4 >= 2**32 - 128 else "WAV",
        ) as wav:
            for x in sf.blocks(full, blocksize=262144, dtype="float32"):
                wav.write(np.rint(x * gain * 32768).astype("int16"))
        if sf.info(edit).frames != sf.info(full).frames:
            raise ValueError("Incomplete working copy")
        report = {
            "project_sha256": sha,
            "audacity": root.attrib["audacityversion"],
            "rate": rate,
            "frames": sf.info(edit).frames,
            "peak": peak,
            "input_gain": gain,
            "original_sha256": digest(full),
            "input_sha256": digest(edit),
            "clips": timeline,
        }
        (out / "project.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            len(timeline),
            "clips",
            report["frames"],
            "frames",
            peak,
            "peak",
            gain,
            "gain",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    extract(**vars(p.parse_args()))
