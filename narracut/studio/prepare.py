"""Turn a `narracut.learning` run into a Sona project ready for spot review.

    python -m narracut.studio.prepare RUN [--breaths MODEL]

RUN is the output folder of `python -m narracut.learning SOURCE RUN ... --render cascade`.
Sona opens RUN itself: this copies the cascade queue next to the draft and writes the
crudo word timings that let Astra name exact cuts (palabras.json). With --breaths it
also cuts the inhales between words with a model from `narracut.learning.breath_cuts`,
recorded in automatico.json so they never count as human edits. Run it before opening
the project in Sona.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import soundfile as sf


def words(utterances, out, rate):
    """palabras.json from an utterances.json, whose words are in source samples."""
    data = json.loads(Path(utterances).read_text(encoding="utf-8"))
    listed = sorted([int(w[0]), int(w[1]), w[2]] for part in data["parts"] for w in part["words"])
    Path(out).write_text(
        json.dumps({"rate": rate, "source": str(utterances), "words": listed}, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(listed)


def mono16k(source, out):
    """The breath model was fit on 16 kHz mono audio; its spectral features depend on it."""
    if not out.exists():
        tmp = out.with_name(out.stem + ".partial" + out.suffix)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source), "-ac", "1", "-ar", "16000", str(tmp)],
            check=True,
        )
        tmp.replace(out)
    return out


def run(root, breaths=None, sure=0.9, doubt=0.5):
    root = Path(root)
    draft, utterances = root / "draft", root / "speech" / "utterances.json"
    for need in (draft / "raw.json", draft / "plan.json", utterances, root / "cascade" / "pendientes.csv"):
        if not need.is_file():
            raise FileNotFoundError(f"Falta {need}: ejecuta narracut.learning con --render cascade")
    if (root / "studio.json").exists():
        raise FileExistsError("El proyecto ya tiene ediciones en studio.json")
    source = json.loads((draft / "raw.json").read_text(encoding="utf-8"))["source"]
    shutil.copy2(root / "cascade" / "pendientes.csv", root / "pendientes.csv")
    summary = {"words": words(utterances, root / "palabras.json", sf.info(source).samplerate)}
    if breaths:
        from narracut.learning import breath_cuts

        audio = mono16k(source, root / "speech" / "crudo-16k.flac")
        summary["breaths"] = breath_cuts.run_apply(breaths, utterances, audio, root, 0.0, sure, doubt)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--breaths", type=Path, help="respiraciones.json from breath_cuts fit")
    ap.add_argument("--sure", type=float, default=0.9)
    ap.add_argument("--doubt", type=float, default=0.5)
    args = ap.parse_args()
    print(json.dumps(run(args.run, args.breaths, args.sure, args.doubt)))
