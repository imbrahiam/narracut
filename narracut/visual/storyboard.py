"""Extract a reference storyboard, using the local published clip as timing guide."""

import argparse
import csv
import io
import itertools
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import soundfile as sf
from PIL import Image, ImageFilter, ImageOps


def cuts(video, total):
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video),
        "-vf",
        "select='gt(scene,0.25)',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    log = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    return sorted(
        {
            0,
            total,
            *[
                round(float(t) * 25)
                for t in re.findall(r"pts_time:([0-9.]+)", log)
                if 0 < float(t) * 25 < total
            ],
        }
    )


def tc(f):
    return f"{f}/25s"


def build(video, voice, folder):
    info = sf.info(voice)
    frames = round(info.duration * 25)
    if info.frames * 25 != frames * info.samplerate:
        raise ValueError("Align the test audio to video frames")
    folder.mkdir(exist_ok=False, parents=True)
    edges = cuts(video, frames)
    root = ET.Element("fcpxml", version="1.10")
    node = ET.SubElement
    resources = node(root, "resources")
    node(
        resources,
        "format",
        id="r1",
        name="FFVideoFormat720p25",
        frameDuration="1/25s",
        width="1280",
        height="720",
        colorSpace="1-1-1 (Rec. 709)",
    )

    def asset(id, path, **kwargs):
        item = node(resources, "asset", id=id, name=path.name, start="0s", **kwargs)
        node(item, "media-rep", kind="original-media", src=path.resolve().as_uri())

    asset(
        "r2",
        voice,
        hasAudio="1",
        audioSources="1",
        audioChannels=str(info.channels),
        audioRate=str(info.samplerate),
        duration=tc(frames),
    )
    project = node(
        node(node(root, "library"), "event", name="NarraCut"),
        "project",
        name="Zombie cajas - referencia",
    )
    seq = node(
        project,
        "sequence",
        format="r1",
        duration=tc(frames),
        tcStart="0s",
        tcFormat="NDF",
        audioRate="48k",
        audioLayout="stereo",
    )
    spine = node(seq, "spine")
    bed = node(
        spine, "gap", name="Referencia", offset="0s", start="0s", duration=tc(frames)
    )
    node(
        bed,
        "asset-clip",
        ref="r2",
        lane="-1",
        offset="0s",
        start="0s",
        duration=tc(frames),
        name="Voz",
    )
    with (folder / "shots.csv").open("w", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "first_frame",
                "end_exclusive",
                "sample_frame",
                "left",
                "right",
                "source",
                "foreground",
                "background",
            ]
        )
        for k, (a, b) in enumerate(itertools.pairwise(edges), 1):
            sample = (a + b) // 2
            data = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str(sample / 25),
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-c:v",
                    "png",
                    "-f",
                    "image2pipe",
                    "-",
                ]
            )
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if im.size != (1280, 720):
                raise ValueError("Expected 720p25 reference")
            src = folder / f"{k:02}-frame.png"
            im.save(src)
            left, right = BOUNDS[k - 1]
            panel = im.crop((left, 0, right, 720))
            back = ImageOps.fit(panel, (1280, 720)).filter(ImageFilter.GaussianBlur(32))
            front = Image.new("RGBA", im.size)
            front.paste(panel, ((1280 - panel.width) // 2, 0))
            paths = []
            for lane, (name, img) in enumerate([("back", back), ("panel", front)], 1):
                path = folder / f"{k:02}-{name}.png"
                img.save(path)
                paths.append(path.name)
                id = f"r{2 * k + lane}"
                asset(id, path, hasVideo="1", duration="0s", format="r1")
                node(
                    bed,
                    "asset-clip",
                    ref=id,
                    lane=str(lane),
                    offset=tc(a),
                    start="0s",
                    duration=tc(b - a),
                    name=path.stem,
                )
            w.writerow([a, b, sample, left, right, src.name, paths[1], paths[0]])
    ET.indent(root)
    (folder / "base.fcpxml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n'
        + ET.tostring(root, encoding="unicode"), encoding="utf-8"
    )
    print(len(edges) - 1, "shots")


# Horizontal framing for the 40-second Zombie cajas reference only.
BOUNDS = [
    (180, 1100),
    (360, 920),
    (390, 900),
    (370, 910),
    (400, 880),
    (110, 1170),
    (385, 895),
    (300, 980),
    (425, 855),
    (300, 980),
    (440, 840),
    (375, 905),
    (378, 902),
    (0, 1280),
    (0, 1280),
    (355, 925),
    (250, 1030),
    (355, 925),
    (300, 980),
]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["video", "voice", "folder"]:
        p.add_argument(key, type=Path)
    build(**vars(p.parse_args()))
