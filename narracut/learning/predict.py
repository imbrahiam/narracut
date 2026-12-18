"""Predict on a new raw recording. No comparison or label inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from narracut import digest
from narracut.audio.raw_edit import auto
from narracut.learning.features import load, read_parts
from narracut.learning.model import Editor, columns, logits, standardize
from narracut.learning.policy import candidates, decide
from narracut.review.listen import save
from narracut.studio import activity


@activity.track("predict", "folder")
def infer(folder, model, utterances, out):
    spec, encoder = read_parts(utterances, folder)
    _, units, x = load(folder)
    info = json.loads((model / "model.json").read_text())
    if encoder["source"] in [info["source"], *info.get("feedback", {})]:
        raise ValueError("Training performance is not an independent test")
    if any(encoder[k] != v for k, v in info["encoder"].items()):
        raise ValueError("Encoder mismatch")
    parts = spec["parts"]
    predictions = {"rules": auto(parts)}
    scores = {}
    for name, item in info["variants"].items():
        stats = model / (name + ".npz")
        if digest(stats) != item["stats"]:
            raise ValueError("Wrong normalization")
        with np.load(stats) as f:
            values = standardize(columns(x, name == "multimodal"), f["mean"], f["std"])
        ensemble = []
        for entry in item["models"]:
            path = model / entry["file"]
            if (
                not path.resolve().is_relative_to(model.resolve())
                or digest(path) != entry["sha256"]
            ):
                raise ValueError("Changed model")
            net = Editor(values.shape[1])
            net.load_weights(str(path))
            ensemble.append(logits(net, values))
        p = expit(np.mean(ensemble, axis=0) / item["temperature"])
        scores[name] = p
        for mode, t in [("draft", 0.5), ("strict", item["strict"])]:
            predictions[name + "-" + mode] = decide(units, p, t)[0]
    strict = predictions["multimodal-strict"]
    consensus = {
        i: k
        for i, k in strict.items()
        if predictions["timing_text-strict"].get(i) == k and parts[i]["words"]
    }
    predictions["consensus"] = consensus
    out.mkdir(parents=True)
    hashes = {}
    for name, drops in predictions.items():
        path = out / (name + ".json")
        save(
            path,
            {
                "utterances_sha256": encoder["utterances"],
                "mode": "explicit",
                "overrides": drops,
            },
        )
        hashes[name] = digest(path)
    np.savez(out / "scores.npz", **scores)
    with (out / "review.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "unit",
                "raw_start_s",
                "raw_end_s",
                "proposed_keep_words",
                "conservative_keep_words",
                "max_score",
                "review",
                "context",
            ]
        )
        for i, peak, reason in candidates(
            parts,
            units,
            scores["multimodal"],
            predictions["rules"],
            predictions["multimodal-draft"],
            consensus,
        ):
            part = parts[i]
            draft = predictions["multimodal-draft"].get(i)
            w.writerow(
                [
                    i,
                    part["a"] / 200,
                    part["b"] / 200,
                    draft,
                    consensus.get(i),
                    round(float(peak), 4),
                    reason,
                    " | ".join(q["text"] for q in parts[max(0, i - 1) : i + 2]),
                ]
            )
    save(
        out / "frozen.json",
        {
            "model": digest(model / "model.json"),
            "training_source": info["source"],
            "feedback_sources": list(info.get("feedback", {})),
            "source": encoder["source"],
            "features": digest(folder / "features.json"),
            "scores": digest(out / "scores.npz"),
            "decisions": hashes,
            "review": digest(out / "review.csv"),
        },
    )
    print({name: len(pred) for name, pred in predictions.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "model", "utterances", "out"):
        p.add_argument(name, type=Path)
    infer(**vars(p.parse_args()))
