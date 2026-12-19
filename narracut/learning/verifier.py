"""Train a second, independent take classifier and freeze combined edit proposals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from narracut import digest
from narracut.asr.backend import same_encoder
from narracut.audio.edit_map import job_metadata
from narracut.audio.raw_edit import norm
from narracut.learning.features import load, read_parts
from narracut.learning.omissions import suspicious_intervals
from narracut.learning.policy import (
    candidates,
    decide,
    groups,
    labels,
    metrics,
    threshold_for,
    with_human_labels,
)
from narracut.review.listen import save
from narracut.studio import activity


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(folder, second):
    meta, units, _ = load(folder)
    info = read(second / "pairs.json")
    enc = read(second / "encoder.json")
    if not (
        info["source"] == meta["source"] == enc["source"]
        and info["utterances"] == meta["utterances"] == enc["utterances"]
        and info["first"] == digest(folder / "features.json")
        and info["second"] == digest(second / "encoder.json")
        and enc["states"] == digest(second / "states.npy")
        and info["pairs"] == digest(second / "pairs.npz")
        and enc["alignment_weights"] == meta["weights"] != enc["weights"]
        and info["version"] == 1
    ):
        raise ValueError("Mismatched verifier features")
    with np.load(second / "pairs.npz") as f:
        x, targets = f["x"], f["targets"]
    if len(x) != len(units) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    spec = {
        k: enc[k] for k in ("weights", "alignment_weights", "layers", "hop", "backend")
    }
    return info, spec, units, x, targets


def acoustic_data(second, x):
    """Retake features at each potential boundary, plus the larger encoder vectors."""
    states = np.load(second / "states.npy").reshape(len(x), -1)
    # Local alignment, relative boundary, position, and neighboring pause evidence.
    cols = [*range(13), *range(39, 49), 52, 53, 54, 71, 72, 73, 87, 88]
    return np.column_stack([x[:, cols], states]).astype(np.float32)


def neural(second, x, y, train, dev, cal, out):
    from narracut.learning.model import logits, standardize
    from narracut.learning.train import fit as train_head

    data = acoustic_data(second, x)
    mean = data[train].mean(0)
    std = data[train].std(0).clip(min=1e-5)
    np.savez(out / "stats.npz", mean=mean, std=std)
    values = standardize(data, mean, std)
    heads = []
    scores = []
    for seed in (419, 727, 953):
        path = out / f"acoustic-{seed}.safetensors"
        net, epochs, loss = train_head(
            values[train], y[train], values[dev], y[dev], path, seed, []
        )
        heads.append(
            {
                "file": path.name,
                "sha256": digest(path),
                "epochs": epochs,
                "dev_loss": loss,
            }
        )
        scores.append(logits(net, values[cal]))
    return heads, np.mean(scores, axis=0)


def neural_scores(model, metadata, second, x):
    from narracut.learning.model import frozen, logits, standardize

    if digest(model / "stats.npz") != metadata["stats"]:
        raise ValueError("Acoustic normalization changed")
    with np.load(model / "stats.npz") as stats:
        values = standardize(acoustic_data(second, x), stats["mean"], stats["std"])
    scores = []
    for entry in metadata["heads"]:
        path = model / entry["file"]
        if (
            not path.resolve().is_relative_to(model.resolve())
            or digest(path) != entry["sha256"]
        ):
            raise ValueError("Acoustic classifier changed")
        scores.append(logits(frozen(path), values))
    return np.mean(scores, axis=0)


def fit(folder, second, job, out, human=None):
    import lightgbm as lgb

    from narracut.learning.train import nll, split

    info, spec, units, x, _ = inputs(folder, second)
    raw = job_metadata(job)
    plan = read(job / "plan.json")
    if not (
        (job / "raw.json").is_file()
        and raw["source_sha256"] == info["source"]
        and plan["asr_sha256"] == info["utterances"]
    ):
        raise ValueError("Training plan does not match")
    y, overrides = with_human_labels(labels(units, plan["spans"]), human)
    train, dev, cal = split(units)

    def dataset(s):
        known = y[s] >= 0
        if len(np.unique(y[s][known])) != 2:
            raise ValueError("Both labels required")
        return x[s][known], y[s][known]

    out.mkdir(parents=True)
    train_data = lgb.Dataset(*dataset(train))
    dev_data = lgb.Dataset(*dataset(dev), reference=train_data)
    models = []
    scores = []
    for seed, leaves in [(127, 9), (239, 15), (431, 23)]:
        params = {
            "objective": "binary",
            "learning_rate": 0.055,
            "num_leaves": leaves,
            "max_depth": 8,
            "min_data_in_leaf": 24,
            "lambda_l2": 1.5,
            "feature_fraction": 0.72,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 4,
            "verbosity": -1,
        }
        model = lgb.train(
            params,
            train_data,
            num_boost_round=420,
            valid_sets=[dev_data],
            callbacks=[lgb.early_stopping(32, verbose=False)],
        )
        path = out / f"trees-{seed}.txt"
        model.save_model(str(path))
        models.append(
            {
                "file": path.name,
                "sha256": digest(path),
                "iterations": model.best_iteration,
                "dev_loss": model.best_score["valid_0"]["binary_logloss"],
            }
        )
        scores.append(model.predict(x[cal], raw_score=True, num_threads=4))
    heads, sound = neural(second, x, y, train, dev, cal, out)
    z = (np.mean(scores, axis=0) + sound) / 2
    t = float(
        minimize_scalar(nll, args=(z, y[cal]), bounds=(0.4, 4), method="bounded").x
    )
    p = expit(z / t)
    strict = threshold_for(units[cal], y[cal], p)
    result = {
        "source": info["source"],
        "pairs": digest(second / "pairs.json"),
        "plan": raw["plan_sha256"],
        "encoder": spec,
        "version": 1,
        "backend": lgb.__version__,
        "models": models,
        "heads": heads,
        "stats": digest(out / "stats.npz"),
        "temperature": t,
        "strict": strict,
        "splits": [len(units[s]) for s in (train, dev, cal)],
        "known": [int(np.sum(y[s] >= 0)) for s in (train, dev, cal)],
        **({"human_labels": overrides} if overrides else {}),
        "calibration": {
            k: metrics(units[cal], y[cal], decide(units[cal], p, v)[1])
            for k, v in [("draft", 0.5), ("strict", strict)]
        },
    }
    save(out / "verifier.json", result)
    print(result)


def repeated_inside(part):
    """Find short restarts, even when ASR put both attempts in one unbroken take."""
    words = [norm(w) for _, _, w in part["words"]]
    resume = 0
    for j, w in enumerate(words):
        if not w or j < resume:
            continue
        best = None
        for gap in range(1, min(13, len(words) - j)):
            n = 0
            while (
                n < gap
                and j + gap + n < len(words)
                and words[j + n] == words[j + gap + n]
            ):
                n += 1
            if (n >= 2 and n + 2 >= gap) or n == gap == 1:
                best = max(best or (0, 0), (n, -gap))
        if best:
            n, g = best
            yield j, j - g, n
            resume = j - g + n


def combine(units, parts, first, other, strict, targets, consensus):
    # Average log odds. Both models share timing, so confidence is not independent.
    mix = expit(
        (logit(first.clip(1e-6, 1 - 1e-6)) + logit(other.clip(1e-6, 1 - 1e-6))) / 2
    )
    proposed = decide(units, mix, 0.5)[0]
    verifier = decide(units, other, 0.5)[0]
    base = decide(units, first, 0.5)[0]
    checked = {i: k for i, k in base.items() if verifier.get(i) == k}
    strong = decide(units, other, strict)[0]
    # Protect chain endings. A verifier cannot count a replacement that is itself discarded.
    safe = {}
    for i, a, b in reversed(list(groups(units))):
        if i not in checked or i not in strong or strong[i] != checked[i]:
            continue
        k = checked[i]
        if min(first[a + k : b]) < 0.8 or b - a - k < 2 or not parts[i]["words"]:
            continue
        target = int(targets[a + k])
        if not b <= target < len(units):
            continue
        j = int(units[target, 0])
        suffix = [norm(w) for _, _, w in parts[i]["words"][k:]]
        retained = [norm(w) for _, _, w in parts[j]["words"][: safe.get(j)]]
        if (
            j <= i + 3
            and all(suffix)
            and sum(map(len, suffix)) >= 8
            and retained[: len(suffix)] == suffix
            and len(retained) > len(suffix)
            and (consensus.get(i) == k or parts[i]["text"].endswith(("...", "…", "-")))
        ):
            safe[i] = k
    return {
        "verifier": verifier,
        "combined": proposed,
        "agreement": checked,
        "protected": safe,
    }, mix


@activity.track("verifier", "folder")
def predict(folder, second, utterances, first, model, out):
    import lightgbm as lgb

    spec, _ = read_parts(utterances, folder)
    parts = spec["parts"]
    info, enc, units, x, targets = inputs(folder, second)
    frozen = read(first / "frozen.json")
    metadata = read(model / "verifier.json")
    excluded = {
        frozen["training_source"],
        *frozen.get("feedback_sources", []),
        metadata["source"],
    }
    if not (
        frozen["source"] == info["source"]
        and info["source"] not in excluded
        and frozen["features"] == info["first"]
        and frozen["scores"] == digest(first / "scores.npz")
        and same_encoder(metadata["encoder"], enc)
        and metadata["version"] == info["version"]
    ):
        raise ValueError("Contaminated or mismatched verifier input")
    scores = []
    for item in metadata["models"]:
        path = model / item["file"]
        if (
            not path.resolve().is_relative_to(model.resolve())
            or digest(path) != item["sha256"]
        ):
            raise ValueError("Verifier changed")
        net = lgb.Booster(model_file=str(path))
        scores.append(net.predict(x, raw_score=True, num_threads=4))
    sound = neural_scores(model, metadata, second, x)
    prob = expit((np.mean(scores, axis=0) + sound) / (2 * metadata["temperature"]))
    with np.load(first / "scores.npz") as f:
        primary = f["multimodal"]
        text = f["timing_text"]
    original = {}
    for name, sha in frozen["decisions"].items():
        path = first / (name + ".json")
        if not path.resolve().is_relative_to(first.resolve()) or digest(path) != sha:
            raise ValueError("First pass changed")
        original[name] = read(path)
    consensus = {int(i): k for i, k in original["consensus"]["overrides"].items()}
    policies, mix = combine(
        units, parts, primary, prob, metadata["strict"], targets, consensus
    )
    out.mkdir(parents=True)
    hashes = {}
    for name, content in {
        **original,
        **{
            key: {
                "mode": "explicit",
                "utterances_sha256": info["utterances"],
                "overrides": value,
            }
            for key, value in policies.items()
        },
    }.items():
        path = out / (name + ".json")
        save(path, content)
        hashes[name] = digest(path)
    np.savez(
        out / "scores.npz",
        multimodal=primary,
        timing_text=text,
        verifier=prob,
        combined=mix,
    )
    draft_choices = {
        int(i): k for i, k in original["multimodal-draft"]["overrides"].items()
    }
    rules = {int(i): k for i, k in original["rules"]["overrides"].items()}
    previous = {
        i
        for i, _, _ in candidates(
            parts, units, primary, rules, draft_choices, consensus
        )
    }
    with (out / "review.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "unit",
                "start_s",
                "end_s",
                "first",
                "verifier",
                "combined",
                "protected",
                "max_difference",
                "internal_repeats",
                "alignment_alerts",
                "context",
            ]
        )
        for i, a, b in groups(units):
            part = parts[i]
            draft = original["multimodal-draft"]["overrides"].get(str(i))
            inside = list(repeated_inside(part))
            gaps = list(suspicious_intervals(part))
            if (
                i not in previous
                and not gaps
                and i not in policies["verifier"]
                and not inside
                and max(mix[a:b]) < 0.1
                and part["words"]
            ):
                continue
            writer.writerow(
                [
                    i,
                    part["a"] / 200,
                    part["b"] / 200,
                    draft,
                    policies["verifier"].get(i),
                    policies["combined"].get(i),
                    policies["protected"].get(i),
                    round(float(np.max(abs(primary[a:b] - prob[a:b]))), 5),
                    json.dumps(inside),
                    json.dumps(gaps),
                    " | ".join(p["text"] for p in parts[max(0, i - 1) : i + 2]),
                ]
            )
    save(
        out / "frozen.json",
        {
            **frozen,
            "verifier": digest(model / "verifier.json"),
            "pairs": digest(second / "pairs.json"),
            "feedback_sources": sorted(excluded - {frozen["training_source"]}),
            "first": digest(first / "frozen.json"),
            "decisions": hashes,
            "scores": digest(out / "scores.npz"),
            "review": digest(out / "review.csv"),
        },
    )
    print({name: len(value) for name, value in policies.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for name, fields in [
        ("fit", ("folder", "second", "job", "out")),
        ("predict", ("folder", "second", "utterances", "first", "model", "out")),
    ]:
        child = sub.add_parser(name)
        for field in fields:
            child.add_argument(field, type=Path)
        if name == "fit":
            child.add_argument(
                "--human", type=Path, help="Unit labels from partial_reference"
            )
    args = vars(p.parse_args())
    (fit if args.pop("mode") == "fit" else predict)(**args)
