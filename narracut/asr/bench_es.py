"""Compare literal Spanish ASR on the same locally annotated samples."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.asr.literal import audio16, load_model
from narracut.review.preflight import words


def distance(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, word in enumerate(ref):
        prev, row = row, [i + 1]
        for j, pred in enumerate(hyp):
            row.append(min(row[-1] + 1, prev[j + 1] + 1, prev[j] + (word != pred)))
    return row[-1]


def score(reference, text, phrase, expected):
    ref, hyp, needle = map(words, (reference, text, phrase))
    hits = sum(hyp[i : i + len(needle)] == needle for i in range(len(hyp)))
    return {
        "errors": distance(ref, hyp),
        "words": len(ref),
        "phrase": phrase,
        "expected": expected,
        "heard": hits,
        "matched": hits == expected,
    }


def whisper(model, audio):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "excerpt.wav"
        sf.write(src, audio, 16000)
        subprocess.run(
            [
                "whisper-cli",
                "-m",
                str(model),
                "-l",
                "es",
                "-otxt",
                "-np",
                "-bs",
                "1",
                "-bo",
                "1",
                "-f",
                str(src),
                "-of",
                str(src),
            ],
            check=True,
            capture_output=True,
        )
        return " ".join(Path(str(src) + ".txt").read_text(encoding="utf-8").split())


def bench(source, model, out, mode):
    corpus = json.loads(
        (
            Path(__file__).resolve().parents[2] / "data/annotations/asr-es.json"
        ).read_text(encoding="utf-8")
    )
    if digest(source) != corpus["sha256"]:
        raise ValueError("Wrong recording")
    net = load_model(model) if model.is_dir() else None
    results = []
    with sf.SoundFile(source) as f:
        for a, b, ref, phrase, count in corpus["cases"]:
            audio = audio16(f, round(a * f.samplerate), round(b * f.samplerate))
            start = time.monotonic()
            if net is None:
                text = whisper(model, audio)
                timing = []
            else:
                result = net.generate(
                    audio, language="es", transcript_mode=mode, word_timestamps=True
                )
                text = result.text
                timing = [
                    w for segment in result.segments for w in segment.get("words", [])
                ]
            elapsed = time.monotonic() - start
            row = {
                "start": a,
                "end": b,
                "text": text,
                "seconds": elapsed,
                **score(ref, text, phrase, count),
                "timing": timing,
            }
            results.append(row)
            print(a, row["errors"], row["heard"], text, flush=True)
    errors = sum(r["errors"] for r in results)
    count = sum(r["words"] for r in results)
    summary = {
        "model": model.name,
        "mode": mode if net else "whisper-cli",
        "cases": len(results),
        "audio_s": round(sum(r["end"] - r["start"] for r in results), 3),
        "words": count,
        "errors": errors,
        "wer": errors / count,
        "matched": sum(r["matched"] for r in results),
    }
    print(summary)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps({**summary, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "model", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=["verbatim", "clean"], default="verbatim")
    bench(**vars(p.parse_args()))
