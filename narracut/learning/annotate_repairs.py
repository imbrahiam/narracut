"""Create an unlabelled annotation sheet from raw ASR only, with no proposed answers."""

import argparse
from pathlib import Path

from narracut import digest
from narracut.asr.utterances import validate_timing
from narracut.learning.repairs import candidates
from narracut.learning.verifier import read
from narracut.review.listen import save


def template(utterances, session, out):
    if out.exists():
        raise FileExistsError(out)
    if not session.strip():
        raise ValueError("Use a stable source recording ID")
    spec = read(utterances)
    rows = []
    for i, part in enumerate(spec["parts"]):
        validate_timing(part, spec["frames"])
        for j, k in candidates(part):
            rows.append(
                {
                    "unit": i,
                    "first": j,
                    "resume": k,
                    "action": "",
                    "cut": None,
                    "reason": "",
                    "text": part["text"],
                    "words": part["words"],
                }
            )
    save(
        out,
        {
            "source": spec["source_sha256"],
            "utterances": digest(utterances),
            "session": session.strip(),
            "annotation": "Blank template. Listen to raw context before labelling. Source frames at 48 kHz, end exclusive.",
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("utterances", type=Path)
    p.add_argument("session")
    p.add_argument("out", type=Path)
    template(**vars(p.parse_args()))
