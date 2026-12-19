"""Cache native pixels for a public episode and derive a review window."""

import argparse
import hashlib
import io
import json
import re
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import UUID

from PIL import Image

from narracut.visual.library import index, save
from narracut.visual.scenes import build


class Tapas(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img" and "content__img" in a.get("class", "").split():
            self.urls.append(a.get("data-src") or a["src"])


def read(url, origin):
    p = urlsplit(url)
    if (
        p.scheme != "https"
        or p.username
        or p.port
        or not re.fullmatch(
            r"(www\.webtoons\.com|webtoon-phinf\.pstatic\.net|(?:[a-z0-9-]+\.)?tapas\.io|api\.mangadex\.org|[a-z0-9-]+\.mangadex\.network|uploads\.mangadex\.org)",
            p.hostname or "",
        )
    ):
        raise ValueError("Unsupported source")
    with urlopen(
        Request(url, headers={"Referer": origin, "User-Agent": "NarraCut/0.2"}),
        timeout=25,
    ) as r:
        data = r.read(24000001)
    if len(data) > 24000000:
        raise ValueError("Image too large")
    return data


def chapters(title, chapter, lang):
    q = urlencode(
        {
            "manga": str(UUID(title)),
            "translatedLanguage[]": lang,
            "chapter": chapter,
            "limit": 100,
        }
    )
    data = json.loads(
        read(f"https://api.mangadex.org/chapter?{q}", "https://mangadex.org/")
    )
    return [
        {
            "chapter": c["attributes"]["chapter"],
            "language": c["attributes"]["translatedLanguage"],
            "pages": c["attributes"]["pages"],
            "url": c["attributes"]["externalUrl"]
            or "https://mangadex.org/chapter/" + c["id"],
        }
        for c in data["data"]
        if not c["attributes"]["isUnavailable"]
    ]


def resolve(url):
    u = urlsplit(url)
    if u.netloc == "tapas.io" and re.fullmatch("/episode/[0-9]+", u.path):
        parser = Tapas()
        parser.feed(read(url, "https://tapas.io/").decode())
        return parser.urls
    if u.netloc == "mangadex.org" and u.path.startswith("/chapter/"):
        chapter = UUID(u.path.split("/")[2])
        d = json.loads(
            read(
                "https://api.mangadex.org/at-home/server/" + str(chapter),
                "https://mangadex.org/",
            )
        )
        return [
            f"{d['baseUrl']}/data/{d['chapter']['hash']}/{name}"
            for name in d["chapter"]["data"]
        ]
    raise ValueError("Supply a public episode URL")


def prepare(url, start, count, out, no_ocr=False):
    if not 1 <= count <= 20 or start < 1:
        raise ValueError("Use 1–20 images starting at 1 or higher")
    if urlsplit(url).netloc == "www.webtoons.com":
        folder, urls = index(url, Path("work/webtoon"))
        total = len(urls)
    else:
        folder = Path("work/episodes") / hashlib.sha256(url.encode()).hexdigest()[:24]
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / "index.json"
        urls = None
        total = json.loads(meta.read_text(encoding="utf-8"))["total"] if meta.exists() else 0
        if not total:
            urls = resolve(url)
            total = len(urls)
            if not total:
                raise ValueError("No readable images")
            save(meta, json.dumps({"url": url, "total": total}).encode())
    if start > total:
        raise ValueError("Start exceeds image count")
    # Include a neighboring tile on each side to detect dialogue crossing a seam.
    first = max(1, start - 1)
    last = min(total, start + count)
    paths = []
    for i in range(first, last + 1):
        file = folder / f"{i:04}.img"
        if not file.exists():
            if urls is None:
                urls = resolve(url)
            if len(urls) != total:
                raise ValueError("Edition changed: refresh cache")
            blob = read(urls[i - 1], url)
            with Image.open(io.BytesIO(blob)) as im:
                im.verify()
            save(file, blob)
        paths.append(file)
    key = {
        "url": url,
        "first": first,
        "last": last,
        "total": total,
        "ocr": not no_ocr,
        "hashes": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
    }
    if (
        (out / "window.json").exists()
        and json.loads((out / "window.json").read_text(encoding="utf-8")) == key
        and (out / "review.jpg").exists()
        and (out / "scenes.json").exists()
        and all(
            (out / s["file"]).exists()
            for s in json.loads((out / "scenes.json").read_text(encoding="utf-8"))["scenes"]
        )
    ):
        print("Cached", out / "review.jpg")
        return
    if out.exists():
        raise FileExistsError("Use a different output folder for a different window")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "panels"
        build(paths, stage, no_ocr)
        save(stage / "window.json", json.dumps(key, indent=2).encode())
        stage.rename(out)
    print(out / "review.jpg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    query = sub.add_parser("chapters")
    query.add_argument("title")
    query.add_argument("chapter")
    query.add_argument("--lang", default="en")
    panels = sub.add_parser("panels")
    panels.add_argument("url")
    panels.add_argument("out", type=Path)
    panels.add_argument("--start", type=int, default=1)
    panels.add_argument("--count", type=int, default=6)
    panels.add_argument("--no-ocr", action="store_true")
    args = p.parse_args()
    if args.cmd == "chapters":
        print(json.dumps(chapters(args.title, args.chapter, args.lang), indent=2))
    else:
        prepare(args.url, args.start, args.count, args.out, args.no_ocr)
