"""One command from a raw recording to model proposals and a listening queue."""

import argparse
from pathlib import Path

from narracut.asr.literal import run as literal
from narracut.asr.utterances import run as transcribe
from narracut.audio.raw_edit import run as render
from narracut.learning import (
    boundaries,
    cascade,
    context_repairs,
    guard,
    prosody,
    repairs,
    rescan,
)
from narracut.learning.encode import extract
from narracut.learning.features import prepare
from narracut.learning.feedback import queue
from narracut.learning.omissions import report
from narracut.learning.predict import infer
from narracut.learning.retakes import build
from narracut.learning.verifier import predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--encoder",
        type=Path,
        default=Path("work/models/cohere-transcribe-2.0-nano-8bit"),
    )
    p.add_argument("--model", type=Path, default=Path("work/learning/model-01"))
    p.add_argument(
        "--verify",
        action="store_true",
        help="Run the independent raw verifier and flag missing speech",
    )
    p.add_argument(
        "--verifier", type=Path, default=Path("work/learning/verifier-02/model")
    )
    p.add_argument(
        "--second-encoder",
        type=Path,
        default=Path("work/models/cohere-transcribe-2.0-8bit"),
    )
    p.add_argument(
        "--boundaries",
        action="store_true",
        help="Also run the waveform and cut-start verifier",
    )
    p.add_argument(
        "--boundary-model", type=Path, default=Path("work/learning/verifier-03/model")
    )
    p.add_argument(
        "--repairs",
        action="store_true",
        help="Propose internal repairs and conservative suffix vetoes",
    )
    p.add_argument(
        "--session",
        help="Stable original recording ID, shared by all excerpts and re-encodings",
    )
    p.add_argument(
        "--repair-model", type=Path, default=Path("work/learning/repairs-04/model")
    )
    p.add_argument(
        "--blend-threshold",
        type=float,
        default=0.5,
        help="Threshold of boundary-blend. 0.5 reproduces 03 and 04",
    )
    p.add_argument(
        "--cascade",
        action="store_true",
        help="After the context pass, let Astra hear the uncertain band (uses account limits)",
    )
    p.add_argument(
        "--listen-transport",
        choices=("auto", "proxy", "codex"),
        default="auto",
        help="Route for --cascade: Sona's API / CLIProxy or the signed-in Codex account",
    )
    third = [
        "boundary-" + s
        for s in (
            "backed",
            "precise",
            "draft",
            "strict",
            "blend",
            "cautious",
            "agreement",
        )
    ]
    checked = ["combined", "agreement", "protected", "verifier"]
    p.add_argument(
        "--render",
        choices=[
            "consensus",
            "multimodal-strict",
            "multimodal-draft",
            *checked,
            *third,
            "repairs",
            "guarded",
            "context",
            "cascade",
            "cascade-local",
        ],
    )
    args = p.parse_args()
    dest = args.out
    pred = dest / "predictions"
    features = dest / "features"
    parts = dest / "speech" / "utterances.json"
    if args.render == "cascade-local" and args.cascade:
        p.error("--cascade requests external listening and conflicts with cascade-local")
    if args.render in ("cascade", "cascade-local"):
        args.cascade = True
    use_repairs = args.repairs or args.cascade or args.render in (
        "repairs",
        "guarded",
        "context",
        "cascade",
    )
    if use_repairs:
        if not args.session or not args.session.strip():
            p.error("--session is required for repairs")
        if not (args.repair_model / "model.json").is_file():
            p.error(f"Missing repair model in {args.repair_model}")
        if (
            args.session.strip().casefold()
            == repairs.read(args.repair_model / "model.json")["session"]
            .strip()
            .casefold()
        ):
            p.error("Training session cannot be used for prediction")
    use_boundaries = args.boundaries or args.render in third or use_repairs
    if use_boundaries and not (args.boundary_model / "boundaries.json").is_file():
        p.error(f"Missing boundary model in {args.boundary_model}")
    verify = args.verify or args.render in checked or use_boundaries
    if verify:
        import importlib.util

        for name in ("rapidfuzz", "lightgbm"):
            if importlib.util.find_spec(name) is None:
                p.error(f"Missing {name}. See docs/LEARNING.md")
        for file in [
            args.verifier / "verifier.json",
            args.second_encoder / "model.safetensors",
        ]:
            if not file.is_file():
                p.error(f"Missing {file}")
    if pred.exists() or (dest / "review.csv").exists():
        raise FileExistsError("Use a fresh experiment directory")
    transcribe(args.source, args.encoder, parts.parent)
    if not (features / "encoder.json").exists():
        extract(args.source, parts, args.encoder, features)
    prepare(parts, features)
    infer(features, args.model, parts, pred)
    queue(features, parts, pred, dest / "review.csv")
    if verify:
        report(parts, dest / "omissions.csv")
        second = dest / "second"
        text = literal(args.source, args.encoder, dest / "literal") / "transcript.json"
        extract(args.source, parts, args.second_encoder, second, second_pass=True)
        build(features, parts, text, second)
        predict(features, second, parts, pred, args.verifier, dest / "verified")
        pred = dest / "verified"
    if use_boundaries:
        audio = dest / "prosody"
        prosody.extract(args.source, parts, features, audio)
        boundaries.predict(
            features,
            second,
            audio,
            parts,
            pred,
            args.boundary_model,
            dest / "proposals",
            args.blend_threshold,
        )
        pred = dest / "proposals"
    if use_repairs:
        repairs.predict(
            args.source, parts, pred, args.repair_model, args.session, dest / "repairs"
        )
        guard.generate(args.source, parts, dest / "repairs", dest / "guarded")
        if args.render == "context" or args.cascade:
            context_repairs.generate(
                args.source, parts, text, dest / "repairs", dest / "context-initial"
            )
            rescan.generate(
                args.source,
                parts,
                dest / "repairs",
                dest / "context-initial",
                args.second_encoder,
                dest / "context",
            )
    if args.render == "cascade-local":
        print(cascade.run(
            parts, dest / "context" / "context.json", dest / "proposals" / "scores.npz",
            [], dest / "cascade",
        ))
    elif args.cascade:
        listen(args, parts, dest)
    if args.render:
        if args.render in ("cascade", "cascade-local"):
            render(args.source, parts, dest / "draft", dest / "cascade" / "decisions.json")
            return
        if args.render in ("repairs", "guarded", "context"):
            pred = dest / args.render
        elif args.render in third:
            pred = dest / "proposals"
        elif args.render in checked:
            pred = dest / "verified"
        else:
            pred = dest / "predictions"
        render(args.source, parts, dest / "draft", pred / (args.render + ".json"))


def listen(args, parts, dest):
    """Paired listening rounds (band, then conservative extents), then the cascade.

    Nothing here is a human label.
    """
    import json

    import soundfile as sf

    from narracut.asr.utterances import levels
    from narracut.learning import adjudicate

    spec = json.loads(parts.read_text(encoding="utf-8"))["parts"]
    decisions = dest / "context" / "context.json"
    scores = dest / "proposals" / "scores.npz"
    with sf.SoundFile(args.source) as f:
        db = levels(f)
    client, send, model = adjudicate.transport(args.listen_transport, "low")
    rounds = []
    try:
        adj = adjudicate.Adjudicator(
            args.source, spec, db, json.loads(decisions.read_text(encoding="utf-8")), send, model, "low"
        )
        for n in (1, 2, 3):
            ask = dest / "cascade-listen" / f"ronda-{n}.json"
            ask.parent.mkdir(exist_ok=True)
            cascade.run(parts, decisions, scores, rounds, ask, listen=True)
            items = [tuple(x) for x in json.loads(ask.read_text(encoding="utf-8"))]
            if not items:
                break
            found = adj.run(items, workers=3)
            heard = dest / "cascade-listen" / f"escuchas-{n}.json"
            heard.write_text(
                json.dumps({"meter": adj.meter, "results": list(found.values())}, ensure_ascii=False), encoding="utf-8"
            )
            rounds.append(heard)
    finally:
        if client is not None:
            client.close()
    print(cascade.run(parts, decisions, scores, rounds, dest / "cascade"))


if __name__ == "__main__":
    main()
