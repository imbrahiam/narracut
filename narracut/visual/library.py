"""Prepare on-demand WEBTOON reference sheets for the scenes in a job."""

import argparse
import hashlib
import io
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

from narracut import digest


class Pages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img" and "_images" in a.get("class", "").split():
            self.urls.append(a.get("data-url") or a["src"])


def fetch(url, host, limit):
    u = urlsplit(url)
    if u.scheme != "https" or u.netloc != host:
        raise ValueError("Unexpected host")
    req = Request(url, headers={"Referer": "https://www.webtoons.com/"})
    with urlopen(req, timeout=25) as r:
        if urlsplit(r.url).netloc != host:
            raise ValueError("Unexpected redirect")
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized resource")
    return data


def save(file, data):
    tmp = file.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(file)


def index(url, root):
    folder = root / hashlib.sha256(url.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "index.json"
    if not path.exists():
        parser = Pages()
        parser.feed(fetch(url, "www.webtoons.com", 8_000_000).decode())
        if not parser.urls:
            raise ValueError("No public images in reader")
        save(path, json.dumps({"source": url, "pages": parser.urls}, indent=2).encode())
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["source"] != url:
        raise ValueError("Cache mismatch")
    return folder, record["pages"]


def sheet(folder, urls, start, count):
    if start < 1 or count < 1 or count > 24 or start > len(urls):
        raise ValueError("Invalid window")
    ids = range(start, min(start + count, len(urls) + 1))
    out = folder / f"{start}-{ids[-1]}.jpg"
    if out.exists():
        return out
    board = Image.new("RGB", (4 * 240, 340 * ((len(ids) + 3) // 4)), "#151515")
    draw = ImageDraw.Draw(board)
    for k, i in enumerate(ids):
        file = folder / f"{i:04}.img"
        if not file.exists():
            data = fetch(urls[i - 1], "webtoon-phinf.pstatic.net", 12_000_000)
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            save(file, data)
        with Image.open(file) as im:
            im.thumbnail((236, 310))
            x, y = (k % 4) * 240, (k // 4) * 340
            board.paste(im, (x, y))
            draw.text((x + 4, y + 312), str(i), fill="white")
    buf = io.BytesIO()
    board.save(buf, "JPEG", quality=89)
    save(out, buf.getvalue())
    return out


def prepare(job, episode=None, start=1, count=8):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    ctx = json.loads((job / "context.json").read_text(encoding="utf-8"))
    if (
        ctx["source_sha256"] != state["sha256"]
        or digest(Path(state["source"])) != state["sha256"]
    ):
        raise ValueError("Source mismatch")
    if not ctx.get("title"):
        raise ValueError("Resolve title before indexing")
    root = job.parent / "webtoon"
    records = {}
    for scene in ctx["scenes"]:
        n = scene["episode"]
        if n in records or (episode and n != episode):
            continue
        folder, urls = index(scene["url"], root)
        records[n] = {
            "source": scene["url"],
            "images": len(urls),
            "index": str((folder / "index.json").resolve()),
        }
        if episode:
            first = start if start >= 0 else max(1, len(urls) + 1 + start)
            print(sheet(folder, urls, first, count).resolve())
    if not records:
        raise ValueError("No matching chapter")
    if not episode:
        save(
            job / "library.json",
            json.dumps(
                {"source_sha256": state["sha256"], "episodes": records}, indent=2
            ).encode(),
        )
    print(
        len(records),
        "chapters,",
        sum(r["images"] for r in records.values()),
        "indexed image references",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--episode", type=int)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--count", type=int, default=8)
    prepare(**vars(p.parse_args()))
