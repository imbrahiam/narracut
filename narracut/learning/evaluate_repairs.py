"""Compare frozen plans on source samples. Only aggregate counts leave this evaluator."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from narracut import digest
from narracut.analysis.compare_edit import cover, evaluate, score
from narracut.asr.utterances import levels
from narracut.audio.raw_edit import assemble, validate_choices
from narracut.learning.evaluate import union
from narracut.learning.features import read_parts
from narracut.learning.policy import labels
from narracut.learning.verifier import read
from narracut.review.listen import save


def counts(actual, truth):
    """0 kept, 1 removed, -1 mixed. Penalize any ambiguous removal in the stress test."""
    drop = actual == 1
    touched = actual != 0
    hits = int(np.sum(drop & (truth == 1)))
    wrong = int(np.sum(drop & (truth == 0)))
    total = int(np.sum(truth == 1))
    return {
        "correctly_dropped": hits,
        "wrongly_dropped": wrong,
        "discardable": total,
        "not_fully_removed": total - hits,
        "reference_mixed": int(np.sum(truth < 0)),
        "mixed_dropped": int(np.sum(drop & (truth < 0))),
        "partial": int(np.sum(actual < 0)),
        "partial_on_kept": int(np.sum((actual < 0) & (truth == 0))),
        "precision": hits / (hits + wrong) if hits + wrong else None,
        "recall": hits / total if total else None,
        "pessimistic_precision": hits / int(touched.sum()) if touched.any() else None,
    }


def benchmark(
    folder,
    utterances,
    parent,
    model,
    proposals,
    guarded,
    job,
    reference,
    report,
    context=None,
):
    if report.exists():
        raise FileExistsError(report)
    spec, enc = read_parts(utterances, folder)
    data = read(folder / "features.json")
    root = read(parent / "frozen.json")
    frozen = read(proposals / "frozen.json")
    guard = read(guarded / "frozen.json")
    plan = read(job / "plan.json")
    trained = read(model / "model.json")
    if not (
        enc["source"] == plan["source_sha256"] == root["source"] == frozen["source"]
        and frozen["source"]
        not in {
            trained["source"],
            root["training_source"],
            *root.get("feedback_sources", []),
            *frozen["training_sources"],
        }
        and frozen["session"].strip().casefold()
        != trained["session"].strip().casefold()
        and digest(folder / "features.json") == root["features"]
        and digest(folder / "encoder.json") == data["encoder"]
        and digest(folder / "features.npz") == data["data"]
        and digest(parent / "frozen.json") == frozen["parent"]
        and digest(model / "model.json") == frozen["model"]
        and digest(proposals / "frozen.json") == guard["parent"]
        and digest(guarded / "veto.json") == guard["veto"]
        and digest(proposals / "review.csv") == frozen["review"]
        and digest(job / "decisions.json")
        == plan["decisions_sha256"]
        == frozen["decisions"]
        and digest(utterances) == plan["asr_sha256"]
    ):
        raise ValueError("Stale inputs or training overlap")
    methods = {}
    for name, path, sha in [
        (
            "baseline",
            parent / "boundary-blend.json",
            root["decisions"]["boundary-blend"],
        ),
        ("repairs", proposals / "repairs.json", frozen["decisions"]),
        ("guarded", guarded / "guarded.json", guard["decisions"]),
    ]:
        item = read(path)
        if (
            digest(path) != sha
            or item["utterances_sha256"] != enc["utterances"]
            or item["mode"] != "explicit"
        ):
            raise ValueError("Stale decisions")
        validate_choices(spec["parts"], item, spec["frames"])
        methods[name] = item
    comparison = evaluate(job, reference)
    if context is not None:
        extra = read(context / "frozen.json")
        if "rescan" in extra and digest(context / "readings.json") != extra["readings"]:
            raise ValueError("Changed gap readings")
        draft = context / "draft"
        refined_plan = read(draft / "plan.json")
        decisions = read(context / "context.json")
        if not (
            extra["parent"] == guard["parent"]
            and extra["source"] == enc["source"]
            and digest(context / "context.json")
            == digest(draft / "decisions.json")
            == extra["decisions"]
            == refined_plan["decisions_sha256"]
            and refined_plan["asr_sha256"]
            == enc["utterances"]
            == decisions["utterances_sha256"]
            and decisions["mode"] == "explicit"
        ):
            raise ValueError("Stale context proposals")
        validate_choices(spec["parts"], decisions, spec["frames"])
        methods["context"] = decisions
        check = evaluate(draft, reference)
        if (
            check["reference_map_sha256"] != comparison["reference_map_sha256"]
            or check["reference"] != comparison["reference"]
        ):
            raise ValueError("Changed reference")
    with (reference / "timeline.csv").open(encoding="utf-8") as f:
        rows = union(
            (int(r["source_in_frame"]), int(r["source_out_frame"]))
            for r in csv.DictReader(f)
        )
    if digest(reference / "timeline.csv") != comparison["reference_map_sha256"]:
        raise ValueError("Reference changed")
    with np.load(folder / "features.npz") as loaded:
        units = loaded["units"]
    with sf.SoundFile(read(job / "raw.json")["source"]) as f:
        db = levels(f)
    expected = cover(rows, len(db), spec["frames"])
    truth = labels(units, rows)
    whole = labels(units, rows, whole=True)
    results = {}
    central = {}
    for name, item in methods.items():
        drops = {int(i): n for i, n in item["overrides"].items()}
        spans = assemble(
            spec["parts"], db, drops, item.get("edges"), item.get("internal")
        )
        if name == "repairs" and [list(x) for x in spans] != plan["spans"]:
            raise ValueError("Rendered plan differs from proposed spans")
        if name == "context" and [list(x) for x in spans] != refined_plan["spans"]:
            raise ValueError("Context render differs from frozen plan")
        actual = union(spans)
        if sum(b - a for a, b in actual) != sum(b - a for a, b in spans):
            raise ValueError("Overlapping spans")
        central[name] = labels(units, actual)
        results[name] = {
            "active": score(cover(actual, len(db), spec["frames"]), expected, db > -35),
            "central": counts(central[name], truth),
            "whole": counts(labels(units, actual, whole=True), whole),
            "seconds": sum(b - a for a, b in spans) / 48000,
        }
    with (proposals / "review.csv").open(encoding="utf-8") as f:
        reasons = Counter(row["reason"] for row in csv.DictReader(f))
    change = (central["repairs"] == 1) & (central["baseline"] != 1)
    result = {
        "plan": comparison["plan"],
        "reference": comparison["reference"],
        "reference_map": comparison["reference_map_sha256"],
        "guarded": digest(guarded / "frozen.json"),
        "proposals": guard["parent"],
        "scope": "One previously explored recording. Timed ASR including placeholders. Central half and full word ranges, without fade attenuation. No semantic guarantee.",
        "units": len(units),
        "results": results,
        "additional_removed_centers": {
            s: int(np.sum(change & (truth == n)))
            for s, n in [("discard", 1), ("keep", 0), ("uncertain", -1)]
        },
        "review_reasons": dict(reasons),
        "guard_veto": dict(Counter(read(guarded / "veto.json").values())),
        "certified": False,
        "limitations": [
            "Assisted labels from one recording",
            "No independent unseen session",
            "No exhaustive editorial sign-off",
            "ASR offsets are approximate",
        ],
    }
    if context is not None:
        result["context_plan"] = check["plan"]
        result["context_frozen"] = digest(context / "frozen.json")
        result["limitations"].append(
            "Context rules developed after listening to this recording"
        )
        diff = (central["context"] == 1) & (central["repairs"] != 1)
        result["context_additional_removed_centers"] = {
            s: int(np.sum(diff & (truth == n)))
            for s, n in [("discard", 1), ("keep", 0), ("uncertain", -1)]
        }
    save(report, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in (
        "folder",
        "utterances",
        "parent",
        "model",
        "proposals",
        "guarded",
        "job",
        "reference",
        "report",
    ):
        p.add_argument(field, type=Path)
    p.add_argument("--context", type=Path)
    benchmark(**vars(p.parse_args()))
