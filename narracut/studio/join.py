"""Join a shared montage from the command line: what an agent runs to set up a machine.

    uv run python -m narracut.studio.join "https://sona.brahiam.com#clave" --aup4 obra.aup4
    uv run python -m narracut.studio.join "https://sona.brahiam.com#clave" --raw input.wav --nombre Mark

It takes this machine's copy of the raw (from the Audacity .aup4, or a WAV already
extracted), downloads the montage from the relay, checks that the raw is exactly the
same audio, writes where it lives, saves the collaboration name and the update channel,
and opens the project once to prove it works. Then Sona opens it with everyone's edits.
"""

import argparse
import json
import sys
from pathlib import Path

from narracut import digest

from . import collab, sync, update


def run(code, folder, aup4=None, raw=None, name=None, log=print):
    url, token = sync.parse_code(code)
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if aup4:
        from narracut.audio import audacity

        out = folder / "crudo"
        if not (out / "input.wav").is_file():
            log(f"Extrayendo el crudo de {Path(aup4).name}…")
            audacity.extract(Path(aup4).expanduser().resolve(), out)
        raw = out / "input.wav"
    if raw is None:
        raise SystemExit("Indica --aup4 (el proyecto de Audacity) o --raw (el WAV del crudo).")
    raw = Path(raw).expanduser().resolve()
    if not raw.is_file():
        raise SystemExit(f"No existe {raw}.")

    if name:
        collab.save_name(name)
    (folder / collab.FOLDER).mkdir(exist_ok=True)
    log("Bajando el montaje del servidor…")
    sync.join(folder, code)
    update.remember(url, token)
    meta = folder / "draft" / "raw.json"
    if not meta.is_file():
        raise SystemExit("El servidor aún no tiene el proyecto: el anfitrión debe abrirlo en Sona una vez.")

    data = json.loads(meta.read_text(encoding="utf-8"))
    log("Comprobando que el crudo es exactamente el mismo audio…")
    if digest(raw) != data["source_sha256"]:
        raise SystemExit(
            "Ese crudo no es el del montaje (la huella no coincide). Usa el mismo .aup4 o WAV que el anfitrión."
        )
    data["source"] = str(raw)
    meta.write_text(json.dumps(data, indent=2), encoding="utf-8")

    from .engine import Project

    p = Project(folder)
    p.attach(collab.Log(folder / collab.FOLDER, collab.author_name(), p.key))
    people = [x["name"] for x in p.collab.people()]
    split = collab.read_split(folder / collab.FOLDER) or {}
    summary = {
        "carpeta": str(folder),
        "crudo": str(raw),
        "colaboras_como": p.collab.author,
        "crudo_min": round(p.total / p.rate / 60, 1),
        "montaje_min": round(sum(b - a for a, b in p.spans) / p.rate / 60, 1),
        "personas": people,
        "reparto": split.get("people", []),
    }
    log(json.dumps(summary, ensure_ascii=False, indent=1))
    log("Listo: abre Sona y elige Abrir montaje → esta carpeta (o pásala como argumento a Sona).")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("codigo", help="invitación: https://servidor#clave")
    ap.add_argument("--aup4", type=Path, help="proyecto de Audacity del que sale el crudo")
    ap.add_argument("--raw", type=Path, help="WAV del crudo ya extraído")
    ap.add_argument("--carpeta", type=Path, help="dónde dejar el montaje (por defecto Documentos/Sona/<nombre>)")
    ap.add_argument("--nombre", help="tu nombre de colaboración, el del reparto")
    args = ap.parse_args()
    stem = (args.aup4 or args.raw or Path("montaje")).stem
    folder = args.carpeta or Path.home() / "Documents" / "Sona" / (stem if stem != "input" else "montaje")
    try:
        run(args.codigo, folder, args.aup4, args.raw, args.nombre)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
