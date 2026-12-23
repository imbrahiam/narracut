"""Rank draft utterances for listening without applying any edits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from narracut import digest
from narracut.learning.features import shifted
from narracut.learning.policy import groups, labels
from narracut.review.listen import save


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(root):
    features = root / "features"
    proposals = root / "proposals"
    prosody = root / "prosody"
    enc = read(features / "encoder.json")
    meta = read(features / "features.json")
    frozen = read(proposals / "frozen.json")
    sound = read(prosody / "prosody.json")
    plan = read(root / "draft" / "plan.json")
    if not (
        plan["source_sha256"] == frozen["source"] == enc["source"] == sound["source"]
        and plan["asr_sha256"] == sound["utterances"] == enc["utterances"]
        and frozen["features"] == digest(features / "features.json")
        and meta["encoder"] == digest(features / "encoder.json")
        and meta["data"] == digest(features / "features.npz")
        and frozen["scores"] == digest(proposals / "scores.npz")
        and frozen["prosody"] == digest(prosody / "prosody.json")
        and sound["data"] == digest(prosody / "prosody.npy")
    ):
        raise ValueError("Draft, features and scores must belong to the same run")
    with np.load(features / "features.npz") as f:
        units, x = f["units"], f["x"]
    with np.load(proposals / "scores.npz") as f:
        scores = np.column_stack(
            [
                f[k]
                for k in ("blend", "multimodal", "timing_text", "verifier", "boundary")
            ]
        )
    data = np.column_stack([scores, x, np.load(prosody / "prosody.npy")])
    spec = {k: frozen[k] for k in ("model", "verifier", "boundaries")}
    return units, data, labels(units, plan["spans"]) == 0, spec


def context(data):
    # Each row includes the five model scores, 31 timing/text features and prosody.
    return np.column_stack([data, *[shifted(data[:, :36], i) for i in (-2, -1, 1, 2)]])


def suggestions(units, kept, blend, probability, cuts=None):
    rows = []
    for i, a, b in groups(units):
        idx = np.flatnonzero(kept[a:b]) + a
        if len(idx):
            rows.append(
                (
                    i,
                    int(units[idx[0], 2]),
                    int(units[idx[-1], 3]),
                    float(blend[idx].max()),
                    float(probability[idx].max()),
                    int((cuts[idx] == 1).sum()) if cuts is not None else 0,
                )
            )
    return rows


def prioritize(rows):
    # Preserve the first 50 h2 alerts, then use evidence of missed human cuts.
    baseline = sorted(rows, key=lambda row: -row[3])
    return baseline[:50] + sorted(
        baseline[50:], key=lambda row: -(row[4] + 0.5 * row[3])
    )


def report(rows, limit):
    selected = rows[:limit]
    return {
        "listened": len(selected),
        "hits": sum(r[5] > 0 for r in selected),
        "cut_units": sum(r[5] for r in selected),
        "seconds": round(sum(r[2] - r[1] for r in selected) / 48000, 2),
    }


def fit(root, corrections, out):
    import lightgbm as lgb

    units, data, kept, spec = inputs(root)
    info = read(corrections)
    cuts = np.load(corrections.with_suffix(".npy"))
    if not (
        info["source"] == read(root / "draft" / "plan.json")["source_sha256"]
        and info["counts"]
        == {
            name: int((cuts == v).sum())
            for v, name in ((-1, "unknown"), (0, "keep"), (1, "cut"))
        }
        and info["plan"] == digest(root / "draft" / "plan.json")
        and info["units"] == digest(root / "features" / "features.npz")
        and cuts.shape == (len(units),)
        and np.isin(cuts, [-1, 0, 1]).all()
    ):
        raise ValueError("Corrections do not match this draft")
    # Label the absence of a recorded correction as a negative for ranking only.
    # It is not evidence that a human confirmed the word.
    n = int(units[-1, 0]) + 1
    position = units[:, 0] / n
    train = kept & (position < 0.70)
    test = kept & (position >= 0.78)
    y = cuts == 1
    if any(len(np.unique(y[s])) != 2 for s in (train, test)):
        raise ValueError("Need examples with and without human cuts in both sections")
    x = context(data)
    model = lgb.train(
        {
            "objective": "binary",
            "num_leaves": 16,
            "learning_rate": 0.05,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.75,
            "seed": 419,
            "num_threads": 6,
            "verbosity": -1,
        },
        lgb.Dataset(x[train], label=y[train].astype(int)),
        num_boost_round=140,
    )
    rows = suggestions(units, test, data[:, 0], model.predict(x), cuts)
    baseline = sorted(rows, key=lambda row: -row[3])
    ranked = prioritize(rows)
    summary = {
        "training_units": int(train.sum()),
        "evaluated_utterances": len(rows),
        "positive_utterances": sum(row[5] > 0 for row in rows),
        "budgets": {
            str(k): {"blend": report(baseline, k), "ranker": report(ranked, k)}
            for k in (50, 100, 200)
        },
    }
    out.mkdir(parents=True)
    path = out / "ranker.txt"
    model.save_model(str(path))
    save(
        out / "ranker.json",
        {
            "source": info["source"],
            "models": spec,
            "weights": digest(path),
            "corrections": digest(corrections.with_suffix(".npy")),
            "evaluation": summary,
        },
    )
    return summary


def rank(root, model, out):
    import lightgbm as lgb

    units, data, kept, spec = inputs(root)
    meta = read(model / "ranker.json")
    path = model / "ranker.txt"
    if spec != meta["models"] or digest(path) != meta["weights"]:
        raise ValueError("Different scoring models or changed ranker")
    scores = lgb.Booster(model_file=str(path)).predict(context(data))
    rows = prioritize(suggestions(units, kept, data[:, 0], scores))
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "prioridad",
                "unidad",
                "inicio_original_s",
                "fin_original_s",
                "blend",
                "riesgo",
            ]
        )
        for priority, (i, a, b, blend, score, _) in enumerate(rows, 1):
            writer.writerow([priority, i, a / 48000, b / 48000, blend, score])
    return {"utterances": len(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, arg in [("fit", "corrections"), ("rank", "model")]:
        child = sub.add_parser(name)
        for key in ("root", arg, "out"):
            child.add_argument(key, type=Path)
    args = vars(parser.parse_args())
    print(json.dumps((fit if args.pop("mode") == "fit" else rank)(**args)))
