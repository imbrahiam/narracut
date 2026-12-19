"""Split two adjacent panels along a clear diagonal gutter, or stop for review."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label


def seam(im, text, top=0):
    x = np.asarray(im)
    h, w = x.shape[:2]
    # Use a light paper background only. Keep distant art, lettering and effects.
    mask = x.min(2) < 225
    lab, _ = label(mask, structure=np.ones((3, 3)))
    big = [
        i
        for i, (ys, xs) in enumerate(find_objects(lab), 1)
        if (ys.stop - ys.start) > 0.22 * h and (xs.stop - xs.start) > 0.35 * w
    ]
    if len(big) != 2:
        raise ValueError("Expected two distinct panels")
    a, b = big
    lo = np.where(lab == a, np.arange(h)[:, None], -1).max(0)
    hi = np.where(lab == b, np.arange(h)[:, None], h).min(0)
    cols = np.flatnonzero((lo >= 0) & (hi < h))
    if len(cols) < 0.25 * w or (hi[cols] - lo[cols]).min() < 12:
        raise ValueError("Unclear separation")
    slope = np.polyfit(cols, lo[cols], 1)[0]
    baseline = slope * np.arange(w)
    low = (lo - baseline)[lo >= 0].max()
    high = (hi - baseline)[hi < h].min()
    if high - low < 12:
        raise ValueError("No safe diagonal through gutter")
    cut = np.rint(baseline + (low + high) / 2).astype(int)
    if np.any(cut < 6) or np.any(cut > h - 6) or np.any(abs(np.diff(cut)) > 12):
        raise ValueError("Unstable gutter")
    if any(mask[cut + d, np.arange(w)].any() for d in range(-5, 6)):
        raise ValueError("Gutter crosses visible content")
    for line in text:
        left, y, right, end = line["box"]
        seg = cut[max(0, left - 10) : min(w, right + 10)]
        if len(seg) and seg.max() >= y - top - 12 and seg.min() <= end - top + 12:
            raise ValueError("Gutter touches text")
    return cut


def refine(folder, number):
    data = json.loads((folder / "scenes.json").read_text(encoding="utf-8"))
    row = data["scenes"][number - 1]
    im = Image.open(folder / row["file"]).convert("RGB")
    cut = seam(im, row["text"], row["box"][1])
    directory = folder / f"split-{number:03}"
    directory.mkdir()
    for i, mask in enumerate(
        [np.arange(im.height)[:, None] < cut, np.arange(im.height)[:, None] >= cut]
    ):
        piece = im.copy()
        piece.putalpha(Image.fromarray(mask.astype("uint8") * 255))
        piece.crop(piece.getbbox()).save(directory / f"{i + 1}.png")
    (directory / "seam.json").write_text(
        json.dumps(
            {"file": row["file"], "y_by_column": cut.tolist(), "status": "needs_review"}
        ), encoding="utf-8"
    )
    print(directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("number", type=int)
    refine(**vars(p.parse_args()))
