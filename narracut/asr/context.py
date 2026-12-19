"""Retrieve contextual leads for an editor. Never rewrite audio or review decisions."""

import argparse
import html
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from narracut import digest

ROOT = Path(__file__).resolve().parents[2]


def norm(s):
    s = unicodedata.normalize("NFKD", s.casefold()).encode("ascii", "ignore").decode()
    return " " + " ".join(re.findall("[a-z0-9]+", s)) + " "


def evidence(text, groups):
    return [
        next(a for a in g if norm(a) in text)
        for g in groups
        if any(norm(a) in text for a in g)
    ]


def identify(rows, profiles):
    corpus = norm(" ".join(r["text"] for r in rows))
    hits = []
    for p in profiles:
        clues = evidence(corpus, p["identity"])
        if len(clues) >= 3 and evidence(corpus, p["identity"][:2]):
            hits.append((p, clues))
    result = {
        "candidates": [
            {"title": p["title"], "source": p["source"], "clues": c} for p, c in hits
        ],
        "scenes": [],
        "variants": [],
        "aliases": [],
    }
    for r in rows:
        if re.search(
            r"\b(llamaremos|le pusimos|llamaremos a|vamos a llamar|le diremos)\b",
            norm(r["text"]),
        ):
            result["aliases"].append(r)
    if len(hits) != 1:
        return result
    profile = hits[0][0]
    result.update(
        title=profile["title"], medium=profile["medium"], names=profile["names"]
    )
    texts = [norm(r["text"]) for r in rows]
    for name in profile["names"]:
        for v in name["variants"]:
            indexes = [i for i, t in enumerate(texts) if norm(v) in t]
            if indexes:
                result["variants"].append(
                    {
                        "heard_by_asr": v,
                        "compare": name["canonical"],
                        "first": rows[indexes[0]],
                    }
                )
    for n, *groups in profile["scenes"]:
        matches = []
        for i, t in enumerate(texts):
            if not evidence(t, groups):
                continue
            clues = set()
            for j in range(i, len(rows)):
                if rows[j]["end"] - rows[i]["start"] > 90:
                    break
                clues.update(k for k, g in enumerate(groups) if evidence(texts[j], [g]))
                if len(clues) == len(groups):
                    matches.append((rows[j]["end"] - rows[i]["start"], i, j))
                    break
        if matches:
            _, a, b = min(matches)
            result["scenes"].append(
                {
                    "episode": n,
                    "start": rows[a]["start"],
                    "end": rows[b]["end"],
                    "url": profile["episode_url"].format(n=n),
                    "status": "candidate",
                    "clues": evidence(" ".join(texts[a : b + 1]), groups),
                }
            )
    result["scenes"].sort(key=lambda scene: scene["start"])
    return result


def read_index(job, model):
    state = json.loads((job / "review.json").read_text(encoding="utf-8"))
    if digest(Path(state["source"])) != state["sha256"]:
        raise ValueError("Source changed")
    base = job / "asr-v2" / state["sha256"] / digest(model)
    files = sorted(base.glob("*.json"))
    if not files:
        raise ValueError(
            "Run python -m narracut.asr.transcribe for this job and model first"
        )
    rows = []
    for f in files:
        for r in json.loads(f.read_text(encoding="utf-8")):
            rows.append({**r, "block": int(f.stem)})
    return state, files, sorted(rows, key=lambda r: r["start"])


def rank(episodes, terms):
    groups = [
        [term]
        for term in dict.fromkeys(norm(t).strip() for t in terms)
        if len(term) >= 3
    ]
    out = []
    for e in episodes:
        summary = html.unescape(re.sub("<[^>]+>", " ", e.get("summary") or ""))
        clues = evidence(norm(e["name"] + " " + summary), groups)
        if len(clues) >= 2:
            out.append(
                {
                    "season": e["season"],
                    "number": e["number"],
                    "title": e["name"],
                    "url": e["url"],
                    "clues": clues,
                    "summary": summary,
                }
            )
    return sorted(out, key=lambda r: -len(r["clues"]))[:8]


def tv(path):
    with urlopen("https://api.tvmaze.com/" + path, timeout=15) as response:
        return json.load(response)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["scan", "find"]:
        opt = sub.add_parser(name)
        opt.add_argument("job", type=Path)
        opt.add_argument("--model", type=Path, default=Path("work/models/small.bin"))
        if name == "find":
            opt.add_argument("terms", nargs="+")
    sub.add_parser("shows").add_argument("title")
    ep = sub.add_parser("episodes")
    ep.add_argument("id", type=int)
    ep.add_argument("terms", nargs="+")
    args = p.parse_args()
    if args.cmd == "shows":
        output = [
            {
                k: item["show"].get(k)
                for k in ["id", "name", "type", "language", "premiered", "url"]
            }
            for item in tv("search/shows?" + urlencode({"q": args.title}))
        ]
    elif args.cmd == "episodes":
        output = rank(tv(f"shows/{args.id}/episodes"), args.terms)
    else:
        state, files, rows = read_index(args.job, args.model)
        if args.cmd == "find":
            output = [
                r for r in rows if any(norm(t) in norm(r["text"]) for t in args.terms)
            ]
        else:
            profiles = [
                json.loads(f.read_text(encoding="utf-8"))
                for f in sorted((ROOT / "references").glob("*.json"))
            ]
            output = identify(rows, profiles)
            output.update(
                source_sha256=state["sha256"],
                indexed=len(files),
                total=len(state["chunks"]),
            )
            (args.job / "context.json").write_text(
                json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
