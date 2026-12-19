"""Discover title candidates. A catalog match does not establish chapter identity."""

import argparse
import hashlib
import html
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

CACHE = Path("work/search-cache")
SITES = {
    "webtoon": "https://www.webtoons.com/en/search?keyword=",
    "webtoon-es": "https://www.webtoons.com/es/search?keyword=",
    "tapas": "https://tapas.io/search?q=",
    "mangadex": "https://api.mangadex.org/manga?limit=5&title=",
    "tvmaze": "https://api.tvmaze.com/search/shows?q=",
}
DIRECTORIES = {
    "al": "https://anilist.co/manga/",
    "ap": "https://www.anime-planet.com/manga/",
    "mal": "https://myanimelist.net/manga/",
    "mu": "https://www.mangaupdates.com/series/",
    "kt": "https://kitsu.io/manga/",
}


def norm(x):
    return " ".join(
        re.findall(
            r"\w+",
            unicodedata.normalize("NFKD", x.lower().replace("’", "'"))
            .encode("ascii", "ignore")
            .decode()
            .replace("_", " "),
        )
    )


def fetch(url):
    CACHE.mkdir(exist_ok=True, parents=True)
    f = CACHE / hashlib.sha256(url.encode()).hexdigest()
    if not f.exists() or time.time() - f.stat().st_mtime > 604800:
        req = Request(
            url, headers={"User-Agent": "NarraCut/0.2 (editorial reference lookup)"}
        )
        with urlopen(req, timeout=12) as r:
            body = r.read(4000000).decode()
        if "just a moment..." in body[:500].lower():
            raise ValueError("Browser verification required")
        if "api." in url:
            json.loads(body)
        f.write_text(body, encoding="utf-8")
        time.sleep(0.6)
    return f.read_text(encoding="utf-8")


def parse(site, body, q):
    rows = []

    def add(title, url, extra=None, aliases=None):
        if not norm(q) or norm(q) not in [norm(s) for s in [title, *(aliases or [])]]:
            return
        if any(r["url"] == url for r in rows):
            return
        rows.append(
            {
                "site": site,
                "title": title,
                "url": url,
                "related": extra or [],
                "status": "community" if "/canvas/" in url else "candidate",
            }
        )

    if site.startswith("webtoon"):
        for url, title in re.findall(
            r'<a\s+href="(https://www.webtoons.com/[^"]+/list\?title_no=\d+)"[^>]*>(.*?)</a>',
            body,
            re.DOTALL,
        ):
            match = re.search(r'<strong class="title">(.*?)</strong>', title, re.DOTALL)
            if match:
                add(html.unescape(re.sub("<[^>]+>", "", match[1])).strip(), url)
    elif site == "tapas":
        for slug, title in re.findall(
            r'href="(/series/[^"?]+)"[^>]*>(.*?)</a>', body, re.DOTALL
        ):
            add(
                html.unescape(re.sub("<[^>]+>", "", title)).strip(),
                "https://tapas.io" + slug,
            )
    elif site == "tvmaze":
        for row in json.loads(body):
            show = row["show"]
            if show["type"] == "Animation":
                add(show["name"], show["url"])
    else:
        for item in json.loads(body)["data"]:
            a = item["attributes"]
            names = list(a["title"].values()) + [
                v for d in a.get("altTitles", []) for v in d.values()
            ]
            links = a.get("links") or {}
            related = [
                prefix + quote(links[k], safe="")
                for k, prefix in DIRECTORIES.items()
                if links.get(k)
            ]
            for k in ("raw", "engtl"):
                link = links.get(k, "")
                if link and urlsplit(link).scheme == "https":
                    related.append(link)
            add(names[0], "https://mangadex.org/title/" + item["id"], related, names)
    return rows


def search(series, episode=""):
    records = [
        {
            "queries": qs,
            "candidates": [],
            "errors": {},
            "fallback": [
                "https://www.google.com/search?q="
                + quote(f'"{q}" {episode} chapter read official'.strip())
                for q in qs
            ],
        }
        for qs in series
    ]

    def worker(site):
        for record in records:
            queries = record["queries"]
            for q in (
                queries
                if site == "mangadex"
                else [queries[-1] if site == "webtoon-es" else queries[0]]
            ):
                try:
                    matches = parse(site, fetch(SITES[site] + quote(q)), q)
                    if matches:
                        record["candidates"].extend(matches)
                        break
                except (OSError, ValueError, KeyError) as e:
                    record["errors"][site] = str(e)
                    break

    with ThreadPoolExecutor(len(SITES)) as pool:
        list(pool.map(worker, SITES))
    for r in records:
        r["candidates"].sort(key=lambda c: c["site"])
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("titles", nargs="*")
    p.add_argument("--channel", action="store_true")
    p.add_argument("--episode", default="")
    args = p.parse_args()
    if args.channel:
        data = json.loads(Path("config/channel.json").read_text(encoding="utf-8"))
        results = search([d["aliases"] for d in data], args.episode)
        for d, r in zip(data, results):
            r.update(playlist=d["playlist"], channel_name=d["name"])
        Path("reports").mkdir(exist_ok=True)
        Path("reports/sources.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(sum(bool(r["candidates"]) for r in results), "of", len(results))
    elif args.titles:
        print(
            json.dumps(
                search([args.titles], args.episode), indent=2, ensure_ascii=False
            )
        )
    else:
        p.error("Provide aliases for a single work or --channel")
