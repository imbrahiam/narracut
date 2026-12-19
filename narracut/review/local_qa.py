"""Local audio review for windows not covered by earlier native reviews."""

import argparse
import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.asr.literal import audio16
from narracut.review.listen import save
from narracut.review.resume_qa import missing, remap

PROMPT = (
    "Escucha la narración en español. Busca errores de grabación: tomas duplicadas, "
    "palabras cortadas por un mal empalme, instrucciones al editor o golpes secos. "
    "Respeta chistes y énfasis. Ignora los extremos del fragmento. Responde SOLO "
    "con una cita literal breve del error audible o NADA si no hay un error claro."
)


def windows(manifest, info, sha):
    if (
        manifest["sha256"] != sha
        or manifest["frames"] != info.frames
        or manifest["rate"] != info.samplerate
        or manifest["mode"] != "qa"
    ):
        raise ValueError("QA and audio mismatch")
    parts = sorted(manifest["parts"], key=lambda p: p["start"])
    gaps = list(missing(parts, info.frames, info.samplerate))
    if [list(gap) for gap in gaps] != manifest["pending"] or sum(
        p["stop"] - p["start"] for p in parts
    ) != manifest["covered_frames"]:
        raise ValueError("Inconsistent review coverage")
    return gaps


def engine(model):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    mx.set_cache_limit(256 * 1024**2)
    network, proc = load(str(model.resolve()))
    if (
        getattr(network, "audio_tower", None) is None
        or getattr(proc, "feature_extractor", None) is None
    ):
        raise ValueError("Audio support required")
    prompt = apply_chat_template(
        proc, network.config, PROMPT, num_audios=1, enable_thinking=False
    )

    def listen(audio):
        result = generate(
            network,
            proc,
            prompt=prompt,
            audio=[audio],
            temperature=0,
            max_tokens=55,
            verbose=False,
        )
        if not result.text.strip() or result.prompt_tokens < len(audio) // 640:
            raise ValueError("Missing audio input or response")
        return {
            "observation": result.text.strip(),
            "prompt_tokens": result.prompt_tokens,
            "generated": result.generation_tokens,
        }

    return listen


def unchanged(job, stage, config, sha, info):
    """Carry forward full local windows only after a stereo PCM comparison."""
    revision = job / "revision.json"
    if not revision.exists():
        return []
    meta = json.loads(revision.read_text(encoding="utf-8"))
    if not meta.get("parent"):
        return []
    parent = Path(meta["parent"])
    path = parent / (stage + "-local.json")
    if not path.exists():
        return []
    old = json.loads(path.read_text(encoding="utf-8"))
    if old["config"] != config:
        return []
    source = parent / (stage + ".wav")
    if digest(source) != old["sha256"]:
        raise ValueError("Parent audio changed")
    results = []
    with sf.SoundFile(source) as f, sf.SoundFile(job / (stage + ".wav")) as g:
        if (f.samplerate, f.channels, f.subtype) != (
            g.samplerate,
            g.channels,
            g.subtype,
        ):
            raise ValueError("Incompatible PCM")
        for r in old["local"]:
            a, b = r["origin"], r["end"]
            if (
                not 0 <= a <= r["start"] < r["stop"] <= b <= f.frames
                or r["sha256"] != old["sha256"]
                or not r["observation"].strip()
            ):
                raise ValueError("Invalid parent observation")
            offset = remap(a, b, meta["cuts"])
            if offset is None or a - offset < 0 or b - offset > info.frames:
                continue
            f.seek(a)
            g.seek(a - offset)
            if not np.array_equal(
                f.read(b - a, dtype="int32"), g.read(b - a, dtype="int32")
            ):
                continue
            shifted = {k: r[k] - offset for k in ("start", "stop", "origin", "end")}
            results.append(
                {**r, **shifted, "sha256": sha, "previous_sha256": old["sha256"]}
            )
    return results


def raw_windows(parent, job, config, sha):
    """Map candidate windows by raw position. Trust only bit-identical stereo PCM."""
    from narracut.audio.edit_map import unchanged_pcm

    old = json.loads((parent / "voice-local.json").read_text(encoding="utf-8"))
    if old["config"] != config:
        return []
    if digest(parent / "voice.wav") != old["sha256"]:
        raise ValueError("Parent audio changed")

    records = []
    with sf.SoundFile(parent / "voice.wav") as f, sf.SoundFile(job / "voice.wav") as g:
        offset = unchanged_pcm(parent, job, f, g)
        for r in old["local"]:
            a, b = r["origin"], r["end"]
            if not (
                0 <= a <= r["start"] < r["stop"] <= b <= f.frames
                and r["sha256"] == old["sha256"]
                and r["observation"].strip()
            ):
                raise ValueError("Invalid previous observation")
            delta = offset(a, b)
            if delta is not None and (
                not records or records[-1]["stop"] <= r["start"] + delta
            ):
                records.append(
                    {
                        **r,
                        **{k: r[k] + delta for k in ("start", "stop", "origin", "end")},
                        "sha256": sha,
                        "previous_sha256": old["sha256"],
                    }
                )
    return records


def run(job, model, *, master_only=False, previous_raw=None):
    began = time.monotonic()
    config = {
        "model": model.name,
        "weights": digest(model / "model.safetensors"),
        "prompt": PROMPT,
        "backend": version("mlx-vlm"),
        "algorithm": 1,
    }
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    evaluate = None
    for stage in ("voice",) if master_only else ("voice", "edit"):
        source = job / (stage + ".wav")
        sha = digest(source)
        info = sf.info(source)
        if master_only:
            # Start a fresh, full pass without importing a previous review.
            manifest = {
                "sha256": sha,
                "frames": info.frames,
                "rate": info.samplerate,
                "mode": "qa",
                "parts": [],
                "covered_frames": 0,
                "pending": list(missing([], info.frames, info.samplerate)),
            }
            manifest["pending"] = [list(gap) for gap in manifest["pending"]]
        else:
            manifest = json.loads((job / (stage + "-qa.json")).read_text(encoding="utf-8"))
        windows(manifest, info, sha)
        if previous_raw:
            if not master_only:
                raise ValueError("Expected --master-only")
            results = raw_windows(previous_raw, job, config, sha)
        else:
            results = [] if master_only else unchanged(job, stage, config, sha, info)
        previous = sorted(manifest["parts"] + results, key=lambda p: p["start"])
        pending = list(missing(previous, info.frames, info.samplerate))
        print(stage, "PCM verified", len(results), "pending", len(pending), flush=True)
        out = job / "local-qa" / stage / key
        out.mkdir(exist_ok=True, parents=True)
        with sf.SoundFile(source) as f:
            for i, (a, b) in enumerate(pending):
                start = max(0, a - 2 * info.samplerate)
                end = min(info.frames, b + 2 * info.samplerate)
                waveform = audio16(f, start, end)
                expected = {
                    "sha256": sha,
                    "start": a,
                    "stop": b,
                    "origin": start,
                    "end": end,
                    "audio_sha256": hashlib.sha256(waveform.tobytes()).hexdigest(),
                    "key": key,
                }
                path = out / f"{a}-{b}.json"
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if (
                        any(record[k] != v for k, v in expected.items())
                        or not record["observation"].strip()
                    ):
                        raise ValueError("Wrong cached observation")
                else:
                    if evaluate is None:
                        evaluate = engine(model)
                    record = {**expected, **evaluate(waveform)}
                    save(path, record)
                results.append(record)
                if i % 10 == 0:
                    print(
                        stage,
                        i,
                        len(pending),
                        round(time.monotonic() - began, 1),
                        record["observation"][:100],
                        flush=True,
                    )
        if digest(source) != sha or list(
            missing(
                sorted(manifest["parts"] + results, key=lambda p: p["start"]),
                info.frames,
                info.samplerate,
            )
        ):
            raise ValueError("Changed or incomplete recording")
        report = {
            "sha256": sha,
            "config": config,
            "rate": info.samplerate,
            "frames": info.frames,
            "previous_frames": manifest["covered_frames"],
            "local_frames": sum(r["stop"] - r["start"] for r in results),
            "local": sorted(results, key=lambda p: p["start"]),
            "scope": "Automated audio inspection only. Evaluate observations before acceptance.",
        }
        save(job / (stage + "-local.json"), report)
        print(stage, "done", len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--master-only",
        action="store_true",
        help="Inspect every master window independently",
    )
    p.add_argument("--previous-raw", type=Path)
    run(**vars(p.parse_args()))
