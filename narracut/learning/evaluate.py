"""Benchmark frozen decisions on a different recording. Report aggregate scores only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.analysis.compare_edit import cover, score
from narracut.asr.utterances import levels
from narracut.audio.raw_edit import assemble, validate_choices
from narracut.learning.diagnostics import paired, suffix_ceiling
from narracut.learning.features import read_parts
from narracut.learning.policy import candidates, groups, labels, metrics
from narracut.review.listen import save


def union(rows):
    result = []
    for a, b in sorted(rows):
        if a < 0 or b <= a:
            raise ValueError("Invalid reference")
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def workload(parts, units, truth, scores, policies):
    selected = [
        i
        for i, _, _ in candidates(
            parts,
            units,
            scores,
            policies["rules"],
            policies["multimodal-draft"],
            policies["consensus"],
        )
    ]
    return selection_metrics(parts, units, truth, selected)


def selection_metrics(parts, units, truth, selected):
    if len(set(selected)) != len(selected) or any(
        not 0 <= i < len(parts) for i in selected
    ):
        raise ValueError("Invalid review indices")
    selected_tokens = np.isin(units[:, 0], selected)
    misses = units[(truth == 1) & ~selected_tokens, 0]
    return {
        "flagged_utterances": len(selected),
        "all_utterances": len(parts),
        "flagged_seconds_without_context": sum(
            parts[i]["b"] - parts[i]["a"] for i in selected
        )
        / 200,
        "discardable_tokens_outside_queue": len(misses),
        "missed_utterances": len(np.unique(misses)),
    }


def matched_queue(units, prior, total, scores):
    """Give the previous classifier the same number of extra listening slots."""
    selected = set(prior)
    if len(selected) != len(prior) or total < len(prior):
        raise ValueError("Invalid review budget")
    peaks = {i: float(max(scores[a:b])) for i, a, b in groups(units)}
    ranked = sorted(
        (i for i in peaks if i not in selected),
        key=lambda i: -peaks[i],
    )
    return [*prior, *ranked[: total - len(prior)]]


def benchmark(folder, utterances, predictions, reference, report):
    frozen = json.loads((predictions / "frozen.json").read_text(encoding="utf-8"))
    if ("boundaries" in frozen or "interior" in frozen) and "verifier" not in frozen:
        raise ValueError("Missing previous verifier")
    spec, meta = read_parts(utterances, folder)
    ref = json.loads((reference / "conform.json").read_text(encoding="utf-8"))
    source = Path(ref["source"])
    if not (
        meta["source"] == ref["sha256"] == frozen["source"] == digest(source)
        and meta["source"]
        not in [frozen["training_source"], *frozen.get("feedback_sources", [])]
        and digest(Path(ref["reference"])) == ref["reference_sha256"]
        and digest(folder / "features.json") == frozen["features"]
        and digest(folder / "encoder.json")
        == json.loads((folder / "features.json").read_text(encoding="utf-8"))["encoder"]
        and digest(folder / "features.npz")
        == json.loads((folder / "features.json").read_text(encoding="utf-8"))["data"]
        and digest(predictions / "scores.npz") == frozen["scores"]
    ):
        raise ValueError("Contamination or mismatched evaluation files")
    with (reference / "timeline.csv").open(encoding="utf-8") as stream:
        rows = [
            (int(r["source_in_frame"]), int(r["source_out_frame"]))
            for r in csv.DictReader(stream)
        ]
    if len(rows) != ref["spans"] or sum(b - a for a, b in rows) != ref["frames"]:
        raise ValueError("Incomplete reference")
    with sf.SoundFile(source) as f:
        if f.samplerate != 48000 or f.frames != spec["frames"]:
            raise ValueError("Invalid source")
        db = levels(f)
    expected = cover(rows, len(db), spec["frames"])
    with np.load(folder / "features.npz") as data:
        units = data["units"]
    truth = labels(units, union(rows))
    results = {}
    policies = {}
    masks = {}
    for name, sha in frozen["decisions"].items():
        path = predictions / (name + ".json")
        if path.resolve().parent != predictions.resolve() or digest(path) != sha:
            raise ValueError("Decisions changed after freeze")
        item = json.loads(path.read_text(encoding="utf-8"))
        if (
            item["mode"] != "explicit"
            or item["utterances_sha256"] != meta["utterances"]
            or item.get("internal")
            or item.get("edges")
        ):
            raise ValueError("Expected frozen suffix decisions")
        validate_choices(spec["parts"], item, spec["frames"])
        drops = {int(key): v for key, v in item["overrides"].items()}
        policies[name] = drops
        spans = assemble(spec["parts"], db, drops)
        if not spans or any(
            b - a <= 288 or i and a < spans[i - 1][1] for i, (a, b) in enumerate(spans)
        ):
            raise ValueError("Invalid spans")
        active = score(cover(spans, len(db), spec["frames"]), expected, db > -35)
        mask = np.array([j >= drops.get(i, 1 << 30) for i, j, *_ in units])
        masks[name] = mask
        results[name] = {
            "seconds": sum(b - a for a, b in spans) / 48000,
            "active": active,
            "units": metrics(units, truth, mask),
        }
    with np.load(predictions / "scores.npz") as scores:
        review = workload(spec["parts"], units, truth, scores["multimodal"], policies)
    result = {
        "frozen": digest(predictions / "frozen.json"),
        "reference_sha256": ref["reference_sha256"],
        "map_sha256": digest(reference / "timeline.csv"),
        "scope": "One held-out recording. Timed ASR tokens including placeholders. Central half, mixed spans ignored. Active source coverage above -35 dBFS. No semantic guarantees.",
        "results": results,
        "suffix_ceiling": suffix_ceiling(units, truth),
        "review": review,
    }
    if "verifier" in frozen:
        path = predictions / "review.csv"
        if digest(path) != frozen["review"]:
            raise ValueError("Changed verifier queue")
        with path.open(encoding="utf-8") as stream:
            queue_rows = list(csv.DictReader(stream))
            indices = [int(row["unit"]) for row in queue_rows]
        result["first_review"] = review
        result["review"] = selection_metrics(spec["parts"], units, truth, indices)
    if "interior" in frozen:
        path = predictions / "interior.csv"
        if digest(path) != frozen["interior"]:
            raise ValueError("Changed interior queue")
        with path.open(encoding="utf-8") as stream:
            marked = [int(row["unit"]) for row in csv.DictReader(stream)]
        if not set(marked).issubset(indices) or len(marked) != len(set(marked)):
            raise ValueError("Invalid interior queue")
        result["suffix_ceiling"] = suffix_ceiling(units, truth, set(marked))
        result["suffix_ceiling"]["interior_queue_size"] = len(marked)
    if "boundaries" in frozen:
        prior = [int(row["unit"]) for row in queue_rows if row["new_alert"] == "False"]
        with np.load(predictions / "scores.npz") as scores:
            matched = matched_queue(units, prior, len(indices), scores["combined"])
        result["prior_review"] = selection_metrics(spec["parts"], units, truth, prior)
        result["prior_review_matched_count"] = selection_metrics(
            spec["parts"], units, truth, matched
        )
        result["paired_blend_minus_verifier"] = paired(
            units, truth, masks["verifier"], masks["boundary-blend"], spec["frames"]
        )
    if report.exists():
        raise FileExistsError(report)
    save(report, result)
    for name, data in results.items():
        print(name, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "utterances", "predictions", "reference", "report"):
        p.add_argument(name, type=Path)
    benchmark(**vars(p.parse_args()))
