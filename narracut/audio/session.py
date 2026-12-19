"""Export sample-accurate REAPER items and Audacity labels from a checked voice job."""

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.audio.edit_map import job_metadata
from narracut.audio.revise import changes


def map_markers(previous, cuts):
    """Carry earlier labels forward in sample units, including inserted audio."""
    edits = list(changes(cuts))
    points = []
    for frame, text in previous:
        offset = 0
        for a, b, _, delta in edits:
            if frame < a:
                break
            if frame < b:
                frame = a
                break
            offset += delta
        points.append((frame - offset, text))
    offset = 0
    for a, _, text, delta in edits:
        points.append((a - offset, text))
        offset += delta
    return sorted(points)


def export(job, *, target=None, raw_file=None, master_file=None, markers=None):
    meta = job_metadata(job)
    audio = job / "voice.wav"
    raw = Path(meta["source"])
    audit = json.loads((job / "audit.json").read_text(encoding="utf-8"))
    if (
        digest(audio) != audit["master_sha256"]
        or digest(raw) != meta["source_sha256"]
        or digest(job / "timeline.csv") != meta["map_sha256_output"]
        or audit["edit_sha256"] != meta["edit_sha256"]
    ):
        raise ValueError("Source or timeline changed")
    target = job if target is None else target
    rate = sf.info(audio).samplerate

    def sec(frame):
        return f"{frame / rate:.10f}"

    def item(file, pos, start, length, fade):
        if '"' in str(file) or "\n" in str(file):
            raise ValueError("Unsupported filename")
        return f"""    <ITEM
      POSITION {sec(pos)}
      LENGTH {sec(length)}
      LOOP 0
      FADEIN 0 {fade} 0 1 0 0 0
      FADEOUT 0 {fade} 0 1 0 0 0
      SOFFS {sec(start)}
      PLAYRATE 1 1 0 -1 0 0.0025
      <SOURCE WAVE
        FILE "{file}"
      >
    >
"""

    with (job / "timeline.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pos = 0
    items = []
    for row in rows:
        a, b, u, v = [
            int(row[k])
            for k in (
                "source_in_frame",
                "source_out_frame",
                "output_in_frame",
                "output_out_frame",
            )
        ]
        if u != pos or v - u != b - a or b <= a:
            raise ValueError("Invalid timeline")
        items.append(item(raw_file or raw, u, a, v - u, 0.003))
        pos = v
    if pos != sf.info(audio).frames:
        raise ValueError("Master length mismatch")
    if markers is None:
        markers = map_markers([], meta.get("cuts", []))
    labels = []
    points = []
    for i, (frame, text) in enumerate(markers, 1):
        if not 0 <= frame <= pos:
            raise ValueError("Marker outside timeline")
        t = sec(frame)
        text = " ".join(text.split()).replace('"', "'")
        labels.append(f"{t}\t{t}\t{text}\n")
        points.append(
            f'  MARKER {i} {t} "{text}" 0 0 1 B {{00000000-0000-0000-0000-{i:012x}}} 0\n'
        )
    (target / "correcciones.txt").write_text("".join(labels), encoding="utf-8")
    (target / "voz.rpp").write_text(f"""<REAPER_PROJECT 0.1 "7.0" 0
  SAMPLERATE {rate} 1 0
{"".join(points)}  <TRACK
    NAME "Voz nivelada"
    MUTESOLO 0 0 0
{item(master_file or audio.name, 0, 0, pos, 0)}  >
  <TRACK
    NAME "Tomas originales editables"
    MUTESOLO 1 0 0
{"".join(items)}  >
>
""", encoding="utf-8")
    return len(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    print(export(**vars(p.parse_args())), "items")
