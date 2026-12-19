"""Get a machine ready to process new recordings with the model, on a Mac or a Windows PC.

    uv sync --locked --extra model
    uv run python -m narracut.learning.setup fetch             # public speech encoders
    uv run python -m narracut.learning.setup unpack pesos.zip  # the trained models
    uv run python -m narracut.learning.setup check

The two speech encoders are public (mlx-community on Hugging Face) and are fetched at a
fixed revision, checked against the digests every processed project records. The
trained models are private: `pack` bundles them on a machine that has them, and the
bundle travels by hand (scp, a USB drive), never through the repository.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "work" / "models"
LEARNING = ROOT / "work" / "learning"
FILES = [
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
]
ENCODERS = {
    "cohere-transcribe-2.0-nano-8bit": (
        "mlx-community/cohere-transcribe-2.0-nano-8bit",
        "a672c2ff33b580749bd81473b4526a1a0b021e9f",
        "f2f6c7d47702ff49b4b17d94f1876d92e136d6abfd74cc2364ddf0769764790f",
    ),
    "cohere-transcribe-2.0-8bit": (
        "mlx-community/cohere-transcribe-2.0-8bit",
        "062c60e1cbad7fdb2591235b569fb8ba6b709f8b",
        "e9b0b6e871d69f3a79567a335775d1db33cf88c5cfec6f90f2f0f2bdb43f8571",
    ),
}
# The trained models `python -m narracut.learning` reads by default, the h2 models trained
# on human labels that new long recordings use (docs/LEARNING.md), and the breath model.
TRAINED = [
    "model-01",
    "verifier-02/model",
    "verifier-03/model",
    "repairs-04/model",
    "labels-05/model-01h2",
    "labels-05/model-02h2",
    "labels-05/model-03h2",
    "labels-06/respiraciones.json",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def download(url, dest, log):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while block := r.read(1 << 22):
            f.write(block)
            done += len(block)
            if total > 1 << 26 and done * 10 // total != shown:
                shown = done * 10 // total
                log(f"  {dest.name}: {done * 100 // total}%")
    part.replace(dest)


def fetch(models=MODELS, log=print):
    for name, (repo, revision, digest) in ENCODERS.items():
        folder = models / name
        weights = folder / "model.safetensors"
        if weights.is_file() and sha256(weights) == digest:
            log(f"{name}: ya está")
            continue
        log(f"{name}: bajando de {repo}…")
        for file in FILES:
            download(f"https://huggingface.co/{repo}/resolve/{revision}/{file}", folder / file, log)
        if sha256(weights) != digest:
            weights.unlink()
            raise SystemExit(f"{name}: la huella no coincide; se borró la descarga.")
        log(f"{name}: listo")


def pack(out, learning=LEARNING):
    manifest = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for entry in TRAINED:
            path = learning / entry
            files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
            if not files or not files[0].exists():
                raise SystemExit(f"Falta {path}")
            for p in files:
                name = p.relative_to(learning).as_posix()
                z.write(p, name)
                manifest[name] = sha256(p)
        z.writestr("manifest.json", json.dumps(manifest, indent=1))
    return manifest


def unpack(bundle, learning=LEARNING):
    with zipfile.ZipFile(bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, digest in manifest.items():
            target = (learning / name).resolve()
            if not target.is_relative_to(learning.resolve()):
                raise SystemExit(f"Ruta inválida en el paquete: {name}")
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"{name}: la huella no coincide")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return manifest


def check(models=MODELS, learning=LEARNING, log=print):
    from narracut.asr import backend

    ok = True
    engine = backend.chosen()
    detail = ""
    try:
        if engine == "torch":
            import torch

            detail = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (sin CUDA: lento)"
        log(f"motor: {backend.name(engine)} {detail}".rstrip())
    except Exception as exc:  # missing extra
        ok = False
        log(f"motor: falta instalar el extra model ({exc}); ejecuta uv sync --locked --extra model")
    for name, (_, _, digest) in ENCODERS.items():
        weights = models / name / "model.safetensors"
        good = weights.is_file() and sha256(weights) == digest
        ok &= good
        log(f"{name}: {'ok' if good else 'falta (setup fetch)'}")
    for entry in TRAINED:
        good = (learning / entry).exists()
        ok &= good
        log(f"{entry}: {'ok' if good else 'falta (setup unpack pesos.zip)'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="baja los codificadores públicos")
    p = sub.add_parser("pack", help="empaqueta los modelos entrenados de este equipo")
    p.add_argument("out", type=Path)
    p = sub.add_parser("unpack", help="instala un paquete de modelos entrenados")
    p.add_argument("bundle", type=Path)
    sub.add_parser("check", help="comprueba motor, codificadores y modelos")
    args = ap.parse_args()
    if args.command == "fetch":
        fetch()
    elif args.command == "pack":
        print(f"{len(pack(args.out))} archivos en {args.out}")
    elif args.command == "unpack":
        print(f"{len(unpack(args.bundle))} archivos instalados en {LEARNING}")
    else:
        sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()
