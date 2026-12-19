"""Bundle a checked revision, portable REAPER session and timed Spanish transcript."""

import argparse
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

from narracut import digest
from narracut.asr.literal import export as export_text
from narracut.audio.edit_map import job_metadata
from narracut.audio.session import export, map_markers
from narracut.review.listen import save
from narracut.review.local_qa import windows
from narracut.review.resume_qa import missing


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def copy_audio(source, target, sha):
    # APFS clones have independent file identities. A hard link would risk the raw.
    if sys.platform == "darwin":
        subprocess.run(["/bin/cp", "-c", str(source), str(target)], check=True)
    else:
        shutil.copyfile(source, target)
    if target.samefile(source) or digest(target) != sha:
        raise ValueError(f"Invalid copy of {source.name}")


def history(job):
    steps = []
    current = job.resolve()
    seen = set()
    while (current / "revision.json").exists():
        if current in seen:
            raise ValueError("Cyclic revision history")
        seen.add(current)
        revision = read(current / "revision.json")
        if "parent" in revision:
            parent = Path(revision["parent"]).resolve()
        else:
            # Older jobs only stored the parent hashes. Require a unique match.
            matches = [
                p.parent
                for p in current.parent.glob("*/conform.json")
                if read(p)["edit_sha256"] == revision["parent_sha256"]
            ]
            if len(matches) != 1:
                raise ValueError("Cannot identify the original conform job")
            parent = matches[0]
        if digest(parent / "timeline.csv") != revision["map_sha256"]:
            raise ValueError("Parent timeline changed")
        steps.append(revision)
        current = parent
    base = read(current / "conform.json")
    sha = base["edit_sha256"]
    labels = []
    chain = []
    for step in reversed(steps):
        if sha != step["parent_sha256"] or step["source_sha256"] != base["sha256"]:
            raise ValueError("Broken revision chain")
        labels = map_markers(labels, step["cuts"])
        sha = step["edit_sha256"]
        chain.append({k: step[k] for k in ("parent_sha256", "edit_sha256", "cuts")})
    return labels, chain


def coverage(prior, local, info, sha):
    windows(prior, info, sha)
    records = local["local"]
    parts = sorted(prior["parts"] + records, key=lambda p: p["start"])
    if (local["sha256"], local["frames"], local["rate"]) != (
        sha,
        info.frames,
        info.samplerate,
    ) or list(missing(parts, info.frames, info.samplerate)):
        raise ValueError("Incomplete or mismatched local review")
    for r in records:
        if (
            r["stop"] <= r["start"]
            or r["sha256"] != sha
            or not r["observation"].strip()
        ):
            raise ValueError("Invalid audio observation")
    return {
        "sha256": sha,
        "frames": info.frames,
        "rate": info.samplerate,
        "previous_models": sorted({p["model"] for p in prior["parts"]}),
        "previous_windows": len(prior["parts"]),
        "previous_frames": prior["covered_frames"],
        "local_model": local["config"]["model"],
        "local_windows": len(records),
        "local_pcm_reused": sum("previous_sha256" in r for r in records),
        "local_frames": sum(r["stop"] - r["start"] for r in records),
        "pending_frames": 0,
    }


def raw_review(job, audit, qa):
    """Package evidence from a full master inspection without claiming editorial approval."""
    meta = job_metadata(job)
    plan = read(job / "plan.json")
    local = read(job / "voice-local.json")
    if (local["frames"], local["sha256"], local["rate"]) != (
        audit["frames"],
        audit["master_sha256"],
        audit["rate"],
    ):
        raise ValueError("Wrong master review")
    rows = local["local"]
    if list(missing(rows, local["frames"], local["rate"])) or any(
        r["stop"] <= r["start"]
        or r["sha256"] != local["sha256"]
        or not r["observation"].strip()
        for r in rows
    ):
        raise ValueError("Incomplete master review")
    if audit["edit_sha256"] != meta["edit_sha256"]:
        raise ValueError("Incorrect raw audit")
    if plan["decisions_sha256"]:
        if digest(job / "decisions.json") != plan["decisions_sha256"]:
            raise ValueError("Decisions changed")
        shutil.copyfile(job / "decisions.json", qa / "decisiones.json")
    shutil.copyfile(job / "plan.json", qa / "plan.json")
    if (job / "comparison.json").exists():
        comparison = read(job / "comparison.json")
        if comparison["plan"] != meta["plan_sha256"]:
            raise ValueError("Evaluation does not belong to this plan")
        save(qa / "comparacion.json", comparison)
    if (job / "reaper.json").exists():
        verification = read(job / "reaper.json")
        if (
            verification["master_sha256"] != audit["master_sha256"]
            or verification["items"] != audit["joins_checked"] + 1
        ):
            raise ValueError("Wrong REAPER render")
        save(qa / "reaper.json", verification)
    return {
        "voice": {
            "sha256": local["sha256"],
            "model": local["config"]["model"],
            "windows": len(rows),
            "pcm_reused": sum("previous_sha256" in r for r in rows),
            "frames": local["frames"],
            "pending_frames": 0,
            "scope": "Automated master inspection, editorial approval pending",
        }
    }


def build(job, transcript, dest, proxy=False, raw_only=False):
    audio, reaper, times, qa = [
        dest / name for name in ("01 Audio", "02 REAPER", "03 Tiempos", "04 Control")
    ]
    for folder in (audio, reaper / "Media", times, qa):
        folder.mkdir(parents=True)
    audit = read(job / "audit.json")
    if raw_only:
        revision = read(job / "raw.json")
        review = raw_review(job, audit, qa)
        labels = []
        chain = [
            {
                "source_sha256": revision["source_sha256"],
                "plan_sha256": revision["plan_sha256"],
                "mode": "raw",
            }
        ]
        scope = "Montaje generado desde el crudo. La segunda escucha automatizada cubre el máster completo. Se revisaron manualmente fragmentos seleccionados."
    else:
        revision = read(job / "revision.json")
        labels, chain = history(job)
        review = {}
        scope = "Se usó la edición limpia como guía y el crudo como fuente."
    copy_audio(
        Path(revision["source"]), reaper / "Media/crudo.wav", revision["source_sha256"]
    )
    for stage, filename, key in [
        ("voice", "voz.wav", "master_sha256"),
        ("edit", "montaje.wav", "edit_sha256"),
    ]:
        target = audio / filename
        copy_audio(job / (stage + ".wav"), target, audit[key])
        info = sf.info(target)
        if (info.frames, info.samplerate) != (audit["frames"], audit["rate"]):
            raise ValueError("Wrong duration")
        if raw_only:
            continue
        review[stage] = coverage(
            read(job / (stage + "-qa.json")),
            read(job / (stage + "-local.json")),
            info,
            audit[key],
        )
    if proxy:
        check = audio / "escucha.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                str(audio / "voz.wav"),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(check),
            ],
            check=True,
        )
        if abs(sf.info(check).duration - audit["seconds"]) > 0.05:
            raise ValueError("Proxy duration mismatch")
    data = read(transcript)
    parts = data["parts"]
    if (
        (data["settings"]["source_sha256"], data["frames"], data["rate"])
        != (audit["master_sha256"], audit["frames"], audit["rate"])
        or not parts
        or parts[0]["start"]
        or parts[-1]["end"] != data["frames"]
        or any(a["end"] != b["start"] for a, b in itertools.pairwise(parts))
    ):
        raise ValueError("Wrong master transcript or incomplete coverage")
    export_text(times, parts, data["rate"])
    (times / "warnings.json").rename(qa / "avisos-asr.json")
    shutil.copyfile(job / "timeline.csv", times / "timeline.csv")
    if digest(times / "timeline.csv") != revision["map_sha256_output"]:
        raise ValueError("Changed timeline")
    raw = "Media/crudo.wav"
    master = "../01 Audio/voz.wav"
    n = export(job, target=reaper, raw_file=raw, master_file=master, markers=labels)
    if labels:
        (reaper / "correcciones.txt").rename(times / "correcciones.txt")
    else:
        (reaper / "correcciones.txt").unlink()
    project = (reaper / "voz.rpp").read_text(encoding="utf-8")
    if (
        n != audit["joins_checked"] + 1
        or re.findall(r'FILE "([^"]+)"', project) != [master] + [raw] * n
        or not all((reaper / media).is_file() for media in (master, raw))
    ):
        raise ValueError("REAPER media mismatch")
    save(qa / "historial.json", chain)
    save(qa / "cobertura.json", review)
    shutil.copyfile(job / "audit.json", qa / "auditoria.json")
    shutil.copyfile(job / "voice.json", qa / "master.json")
    preview = (
        "[Escucha ligera](01%20Audio/escucha.mp3) en mono para revisar. Edita siempre con los WAV."
        if proxy
        else ""
    )
    label_note = (
        "Las marcas también están en correcciones.txt para Audacity." if labels else ""
    )
    (dest / "LEEME.md").write_text(f"""# {dest.name}

Arrastra [voz.wav](01%20Audio/voz.wav) al editor de vídeo desde el segundo cero.
El máster estéreo a 48 kHz y 24 bits mide {audit["loudness"]["i"]} LUFS y {audit["loudness"]["tp"]} dBTP.
[montaje.wav](01%20Audio/montaje.wav) conserva la ganancia original y los fundidos.
{preview}

## Editar en REAPER

Abre [voz.rpp](02%20REAPER/voz.rpp). Suena el máster. Para cambiar tomas, silencia
la primera pista y activa la segunda. Contiene {n} elementos recortados del crudo,
sin el procesamiento del máster. Vuelve a nivelar la voz tras editarla.
Mueve toda la carpeta junta para conservar los enlaces. {label_note}

## Tiempos y control

- [Subtítulos de trabajo](03%20Tiempos/transcript.srt) y [palabras](03%20Tiempos/words.csv) siguen al máster.
  Revisa los nombres y la puntuación antes de publicar. Los tiempos de palabra son aproximados.
- [Mapa](03%20Tiempos/timeline.csv) enlaza crudo y salida en muestras con fin exclusivo.
- [Auditoría](04%20Control/auditoria.json) y [cobertura](04%20Control/cobertura.json) corresponden a los WAV entregados.
  {scope} El análisis automático no certifica que cada decisión editorial sea correcta.
""", encoding="utf-8")
    paths = sorted(p for p in dest.rglob("*") if p.is_file())
    (qa / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(dest)}\n" for p in paths), encoding="utf-8"
    )


def deliver(job, transcript, out, proxy=False, raw_only=False):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / out.name
        build(job, transcript, dest, proxy, raw_only)
        if out.exists():
            raise FileExistsError(out)
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("job", "transcript", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--proxy", action="store_true", help="Add a lightweight listening copy"
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Bundle an independently edited, inspected raw project",
    )
    deliver(**vars(parser.parse_args()))
