"""Lossless, reviewable panel candidates from a consecutive vertical strip."""

import argparse
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def gutters(im, lines, minimum=64):
    a = np.asarray(im)[:, 2:-2]
    flat = (a.min((1, 2)) >= 245) | (a.max((1, 2)) <= 12)
    for line in lines:
        _, y, _, bottom = line["box"]
        flat[max(0, y - 24) : bottom + 24] = False
    return [
        (int(l), int(r))
        for l, r in np.flatnonzero(np.diff(np.r_[False, flat, False])).reshape(-1, 2)
        if r - l >= minimum
    ]


def split(im, lines, minimum=64):
    bands = gutters(im, lines, minimum)
    edges = [0, *[(a + b) // 2 for a, b in bands if a > 0 and b < im.height], im.height]
    result = []
    for top, end in itertools.pairwise(edges):
        # Retain some of each blank margin. Never trim through painted pixels.
        start = next((max(top, b - 36) for a, b in bands if a <= top < b), top)
        stop = next((min(end, a + 36) for a, b in bands if a < end <= b), end)
        if start >= stop or (
            stop - start < 48
            and not any(l["box"][1] < stop and l["box"][3] > start for l in lines)
            and np.asarray(im.crop((0, start, im.width, stop))).std() < 3
        ):
            continue
        text = [
            line for line in lines if line["box"][3] > start and line["box"][1] < stop
        ]
        warnings = []
        if top == 0 or end == im.height:
            warnings.append("check_window_edge")
        if stop - start > im.width * 2.5:
            warnings.append("possible_multiple_panels")
        if any(l["box"][1] - start < 18 or stop - l["box"][3] < 18 for l in text):
            warnings.append("text_near_edge")
        result.append(
            {"box": [0, start, im.width, stop], "text": text, "warnings": warnings}
        )
    return result


def ocr(im, out):
    binary = Path("work/ocr")
    source = Path(__file__).with_name("speech.swift")
    binary.parent.mkdir(exist_ok=True)
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["xcrun", "swiftc", str(source), "-o", str(binary)], check=True)
    # Overlap so a sentence at a file seam is visible to Vision.
    files = []
    for y in range(0, im.height, 2600):
        path = out / f"ocr-{y}.png"
        im.crop((0, y, im.width, min(im.height, y + 3000))).save(path)
        files.append(path)
        if y + 3000 >= im.height:
            break
    rows = json.loads(subprocess.check_output([str(binary), *map(str, files)]))
    lines = []
    for i, batch in enumerate(rows):
        for line in batch:
            box = line["box"]
            box[1] += i * 2600
            box[3] += i * 2600
            if any(
                l["text"] == line["text"]
                and abs(l["box"][1] - box[1]) < 20
                and abs(l["box"][0] - box[0]) < 30
                for l in lines
            ):
                continue
            lines.append(line)
    for path in files:
        path.unlink()
    return lines


def build(files, out, skip_ocr=False, minimum=64):
    if not files or len(files) > 24 or minimum < 16:
        raise ValueError("Use 1–24 consecutive tiles and a gutter >=16px")
    w = 0
    records = []
    h = 0
    for path in files:
        with Image.open(path) as tile:
            if records and w != tile.width:
                raise ValueError("Inconsistent widths")
            w = tile.width
            records.append(
                {
                    "file": str(path.resolve()),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "y": h,
                }
            )
            h += tile.height
    if w * h > 60000000:
        raise ValueError("Split into smaller overlapping windows")
    im = Image.new("RGB", (w, h))
    for r in records:
        with Image.open(r["file"]) as tile:
            im.paste(tile.convert("RGB"), (0, r["y"]))
    out.mkdir(parents=True, exist_ok=False)
    im.save(out / "strip.png")
    lines = [] if skip_ocr else ocr(im, out)
    scenes = split(im, lines, minimum)
    board = Image.new("RGB", (960, 400 * max(1, (len(scenes) + 3) // 4)), "#24262a")
    draw = ImageDraw.Draw(board)
    for k, s in enumerate(scenes):
        x, y, end, b = s["box"]
        s.update(file=f"{k + 1:03}.png", size=[w, b - y], status="needs_review")
        if skip_ocr:
            s["warnings"].append("ocr_unavailable")
        crop = im.crop((x, y, end, b))
        crop.save(out / s["file"])
        with Image.open(out / s["file"]) as saved:
            if saved.tobytes() != crop.tobytes():
                raise ValueError("Pixel mismatch")
        crop.thumbnail((232, 362))
        bx, by = k % 4 * 240, k // 4 * 400
        board.paste(crop, (bx + (240 - crop.width) // 2, by))
        draw.text(
            (bx + 5, by + 366),
            f"{k + 1}   {w} x {b - y}   {'!' if s['warnings'] else ''}",
        )
    board.save(out / "review.jpg", quality=92)
    report = {
        "sources": records,
        "size": [w, h],
        "coordinates": "strip pixels, end exclusive",
        "ocr": not skip_ocr,
        "scenes": scenes,
    }
    (out / "scenes.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(out, len(scenes), "candidates,", len(lines), "text lines")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--skip-ocr", action="store_true")
    p.add_argument("--minimum", type=int, default=64)
    build(**vars(p.parse_args()))
