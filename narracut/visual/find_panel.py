"""Search local scene OCR, optionally restricted to an episode URL."""

import argparse
import json
import re
import unicodedata
from pathlib import Path


def words(text):
    return set(
        re.findall(
            r"\w+",
            "".join(
                c
                for c in unicodedata.normalize("NFKD", text.casefold())
                if not unicodedata.combining(c)
            ),
        )
    )


def search(root, query, url=None):
    terms = words(query)
    if not terms:
        raise ValueError("Provide at least one word")
    results = []
    for path in root.rglob("scenes.json"):
        source = path.with_name("window.json")
        episode = json.loads(source.read_text(encoding="utf-8"))["url"] if source.exists() else None
        if url and episode != url:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["scenes"]:
            line = " ".join(t["text"] for t in row["text"])
            found = terms & words(line)
            if found:
                results.append(
                    {
                        "matches": len(found),
                        "source": episode,
                        "file": str(path.with_name(row["file"]).resolve()),
                        "size": row["size"],
                        "warnings": row["warnings"],
                        "ocr": line[:350],
                    }
                )
    return sorted(results, key=lambda r: (-r["matches"], not r["source"], r["file"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--url")
    p.add_argument("--root", type=Path, default=Path("work"))
    args = p.parse_args()
    print(
        json.dumps(
            search(args.root, args.query, args.url)[:6], ensure_ascii=False, indent=2
        )
    )
