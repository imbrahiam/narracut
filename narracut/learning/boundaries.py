"""Learn where a failed take begins and how much of the phrase to preserve."""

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
from narracut.learning.features import shifted
from narracut.learning.omissions import suspicious_intervals
from narracut.learning.policy import (
    decide,
    groups,
    labels,
    metrics,
    threshold_for,
    with_human_labels,
)
from narracut.learning.verifier import inputs, read, repeated_inside
from narracut.review.listen import save
from narracut.studio import activity


def design(folder, second, prosody):
    info, enc, units, x, _ = inputs(folder, second)
    meta = read(prosody / "prosody.json")
    if (
        meta["source"] != info["source"]
        or meta["utterances"] != info["utterances"]
        or meta["version"] != 1
        or meta["data"] != digest(prosody / "prosody.npy")
    ):
        raise ValueError("Mismatched prosody")
    audio = np.load(prosody / "prosody.npy")
    if audio.shape != (len(units), 40) or not np.isfinite(audio).all():
        raise ValueError("Invalid prosody")
    # Summarize the full utterance and the *next* utterance even for a long suffix.
    bounds = list(groups(units))
    first = np.array([a for _, a, _ in bounds])
    last = np.array([b - 1 for _, _, b in bounds])
    if not np.array_equal(units[first, 0], np.arange(len(bounds))):
        raise ValueError("Missing utterance")
    take = units[:, 0]
    ends = np.column_stack(
        [x[last, 39:49], x[last, 71:102], x[first, :13], audio[first, :8]]
    )
    near = np.column_stack(
        [x[first][:, [0, 1, 3, 5, 8, 10, 47, 48, 51, 53]], audio[first, 8:24]]
    )
    context = np.column_stack([ends, shifted(near, -1), shifted(near, 1)])
    changes = x[:, :13] - shifted(x[:, :13], 1)
    return (
        info,
        enc,
        units,
        np.column_stack(
            [
                x,
                audio,
                shifted(audio[:, :8], 1),
                shifted(audio[:, :8], -1),
                context[take],
                changes,
            ]
        ).astype(np.float32),
    )


def starts(units, y):
    """One possible transition per take. Omit mixed edges and non-suffix edits."""
    result = np.full(len(units), -1)
    for _, a, b in groups(units):
        segment = y[a:b]
        if np.any(segment < 0) or np.any(np.diff(segment) < 0):
            continue
        result[a:b] = np.diff(segment, prepend=0)
    return result


def posterior(units, z):
    """Normalize competing cut starts against keeping the entire utterance."""
    out = np.empty(len(units))
    for _, a, b in groups(units):
        logits = z[a:b]
        weight = np.exp(logits.clip(-40, 40))
        out[a:b] = weight.cumsum() / (1 + weight.sum())
    return out.clip(1e-7, 1 - 1e-7)


def train_models(x, target, train, dev, dest, kind):
    import lightgbm as lgb

    def dataset(s, reference=None):
        ok = target[s] >= 0
        if len(np.unique(target[s][ok])) != 2:
            raise ValueError("Both labels required")
        return lgb.Dataset(x[s][ok], label=target[s][ok], reference=reference)

    base = dataset(train)
    val = dataset(dev, base)
    result = []
    for seed, leaves in [(113, 9), (457, 15), (829, 23)]:
        params = {
            "objective": "binary",
            "learning_rate": 0.055,
            "num_leaves": leaves,
            "max_depth": 8,
            "min_data_in_leaf": 20,
            "lambda_l2": 1.5,
            "feature_fraction": 0.65,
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
            base,
            num_boost_round=400,
            valid_sets=[val],
            callbacks=[lgb.early_stopping(32, verbose=False)],
        )
        path = dest / f"{kind}-{seed}.txt"
        model.save_model(str(path))
        result.append(
            {
                "file": path.name,
                "sha256": digest(path),
                "iterations": model.best_iteration,
                "dev_loss": model.best_score["valid_0"]["binary_logloss"],
            }
        )
        print(kind, seed, model.best_iteration, result[-1]["dev_loss"], flush=True)
    return result


def scores(folder, models, units, x):
    import lightgbm as lgb

    def ensemble(kind):
        values = []
        for entry in models[kind]:
            path = folder / entry["file"]
            if (
                path.resolve().parent != folder.resolve()
                or digest(path) != entry["sha256"]
            ):
                raise ValueError("Boundary model changed")
            model = lgb.Booster(model_file=str(path))
            values.append(model.predict(x, num_threads=4, raw_score=True))
        return np.mean(values, axis=0)

    return ensemble("word"), logit(posterior(units, ensemble("start")))


def partitions(units):
    from narracut.learning.train import split

    # Keep entire utterances inside each partition, including at the guard bands.
    for s in split(units):
        a, b, _ = s.indices(len(units))
        if a and units[a - 1, 0] == units[a, 0]:
            a = np.searchsorted(units[:, 0], units[a, 0], side="right")
        if b < len(units) and units[b - 1, 0] == units[b, 0]:
            b = np.searchsorted(units[:, 0], units[b, 0])
        yield slice(int(a), int(b))


def fit(folder, second, prosody, job, out, human=None):
    import lightgbm as lgb

    from narracut.learning.train import nll

    info, enc, units, x = design(folder, second, prosody)
    raw = job_metadata(job)
    plan = read(job / "plan.json")
    if not (
        (job / "raw.json").is_file()
        and raw["source_sha256"] == info["source"]
        and plan["asr_sha256"] == info["utterances"]
    ):
        raise ValueError("Wrong training recording")
    y, overrides = with_human_labels(labels(units, plan["spans"]), human)
    train, dev, cal = partitions(units)
    if len(np.unique(y[cal][y[cal] >= 0])) != 2:
        raise ValueError("Both classes needed for calibration")
    out.mkdir(parents=True)
    models = {
        kind: train_models(x, target, train, dev, out, kind)
        for kind, target in [("word", y), ("start", starts(units, y))]
    }
    word, start = scores(out, models, units, x)

    # Choose the blend on development only. Reserve calibration for temperature and abstention.
    def mix(alpha):
        return word * (1 - alpha) + start * alpha

    losses = {float(a): nll(1, mix(a)[dev], y[dev]) for a in np.linspace(0, 1, 11)}
    alpha = min(losses, key=losses.get)
    z = mix(alpha)[cal]
    temp = float(
        minimize_scalar(nll, args=(z, y[cal]), bounds=(0.4, 4), method="bounded").x
    )
    p = expit(z / temp)
    strict = threshold_for(units[cal], y[cal], p)
    result = {
        "version": 1,
        "source": info["source"],
        "plan": raw["plan_sha256"],
        "encoder": enc,
        "pairs": digest(second / "pairs.json"),
        "prosody": digest(prosody / "prosody.json"),
        "backend": lgb.__version__,
        "columns": x.shape[1],
        "models": models,
        "alpha": alpha,
        "dev_nll": losses,
        "temperature": temp,
        "strict": strict,
        "splits": [[s.start, s.stop] for s in (train, dev, cal)],
        "supervision": "Raw-only assisted edit, pending human review"
        if overrides is None
        else "Assisted edit with recovered human labels where a partial human edit confirms them",
        **({"human_labels": overrides} if overrides else {}),
        "calibration": {
            name: metrics(units[cal], y[cal], decide(units[cal], p, t)[1])
            for name, t in [("draft", 0.5), ("strict", strict)]
        },
    }
    save(out / "boundaries.json", result)
    print(alpha, temp, strict, result["calibration"], flush=True)


def corroborated(parts, precise):
    """Require a substantial prefix in a later, retained take. Resolve chains backwards."""
    decisions = {}
    for i in sorted(precise, reverse=True):
        k = precise[i]
        source = parts[i]
        suffix = "".join(norm(w) for _, _, w in source["words"][k:])
        if len(suffix) < 6 or len(source["words"]) - k < 2:
            continue
        for j in range(i + 1, min(i + 5, len(parts))):
            if parts[j]["a"] - source["b"] > 3000:
                break
            kept = parts[j]["words"][: decisions.get(j)]
            replacement = "".join(norm(w) for _, _, w in kept)
            if replacement.startswith(suffix) and len(replacement) > len(suffix):
                decisions[i] = k
                break
            # A clipped word can change on the retry. Require the full earlier stem.
            if source["text"].rstrip().endswith(("...", "…", "-")):
                stem = "".join(norm(w) for _, _, w in source["words"][k:-1])
                if (
                    len(stem) >= 8
                    and replacement.startswith(stem)
                    and len(replacement) > len(suffix)
                ):
                    decisions[i] = k
                    break
    return decisions


def policies(units, parts, previous, p, strict, blend_threshold=0.5):
    voice, other, text = (
        previous[k] for k in ("multimodal", "verifier", "timing_text")
    )
    # Equal weights for each acoustic pass. The scores share ASR and are correlated.
    logits = [logit(s.clip(1e-6, 1 - 1e-6)) for s in (voice, other, p)]
    combined = expit(np.mean(logits, axis=0))
    votes = [decide(units, s, 0.5)[0] for s in (voice, other, p, text)]
    confident = decide(units, p, strict)[0]
    shared = {}
    for i, k in confident.items():
        if parts[i]["words"] and all(v.get(i) == k for v in votes):
            shared[i] = k
    # Require a strong vote across *all* discarded words and a stable left edge.
    # Any restart or unclear alignment inside the same utterance goes to listening.
    precise = {}
    for i, a, b in groups(units):
        if i not in shared:
            continue
        k = shared[i]
        part = parts[i]
        if (
            any(repeated_inside(part))
            or any(suspicious_intervals(part))
            or any(right <= left for left, right, _ in part["words"])
            or min(voice[a + k : b]) < 0.90
            or min(other[a + k : b]) < 0.90
            or min(text[a + k : b]) < 0.80
            or (k and combined[a + k - 1] > 0.10)
        ):
            continue
        precise[i] = k
    return {
        "boundary-backed": corroborated(parts, precise),
        "boundary-precise": precise,
        "boundary-draft": votes[2],
        "boundary-strict": confident,
        "boundary-blend": decide(units, combined, blend_threshold)[0],
        "boundary-cautious": decide(units, combined, 0.75)[0],
        "boundary-agreement": shared,
    }, combined


def review_rows(parts, units, previous, proposals, p, blend, old_rows):

    for i, a, b in groups(units):
        part = parts[i]
        peak = float(max(p[a:b]))
        if (
            i not in old_rows
            and peak < 0.02
            and max(blend[a:b]) < 0.1
            and max(previous["verifier"][a:b]) < 0.5
        ):
            continue
        row = old_rows.get(i)
        if row is None:
            row = {
                "unit": i,
                "start_s": part["a"] / 200,
                "end_s": part["b"] / 200,
                "first": "",
                "verifier": "",
                "combined": "",
                "protected": "",
                "max_difference": round(
                    float(
                        max(
                            abs(previous["multimodal"][a:b] - previous["verifier"][a:b])
                        )
                    ),
                    5,
                ),
                "internal_repeats": json.dumps(list(repeated_inside(part))),
                "alignment_alerts": json.dumps(list(suspicious_intervals(part))),
                "context": " | ".join(q["text"] for q in parts[max(0, i - 1) : i + 2]),
            }
        # Keep full precision for decisions. Round display values only.
        yield {
            **row,
            **{name: values.get(i) for name, values in proposals.items()},
            "boundary_peak": round(peak, 5),
            "new_alert": i not in old_rows,
        }


@activity.track("boundaries", "folder")
def predict(
    folder, second, prosody, utterances, verified, model, out, blend_threshold=0.5
):
    info, enc, units, x = design(folder, second, prosody)
    frozen = read(verified / "frozen.json")
    meta = read(model / "boundaries.json")
    sources = {
        frozen["training_source"],
        *frozen.get("feedback_sources", []),
        meta["source"],
    }
    if not (
        meta["version"] == 1
        and same_encoder(meta["encoder"], enc)
        and meta["columns"] == x.shape[1]
        and info["source"] == frozen["source"]
        and info["source"] not in sources
        and info["utterances"] == digest(utterances)
        and info["first"] == frozen["features"]
        and digest(second / "pairs.json") == frozen["pairs"]
        and digest(verified / "review.csv") == frozen["review"]
        and digest(verified / "scores.npz") == frozen["scores"]
    ):
        raise ValueError("Contaminated or mismatched boundary inputs")
    parts = read(utterances)["parts"]
    original = {}
    for key, sha in frozen["decisions"].items():
        path = verified / (key + ".json")
        if path.resolve().parent != verified.resolve() or digest(path) != sha:
            raise ValueError("Prior decisions changed")
        original[key] = path
    with np.load(verified / "scores.npz") as data:
        previous = dict(data)
    word, start = scores(model, meta["models"], units, x)
    z = (1 - meta["alpha"]) * word + meta["alpha"] * start
    p = expit(z / meta["temperature"])
    if not 0 < blend_threshold < 1:
        raise ValueError("Blend threshold must lie between 0 and 1")
    proposals, blend = policies(
        units, parts, previous, p, meta["strict"], blend_threshold
    )
    with (verified / "review.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = [*reader.fieldnames, *proposals, "boundary_peak", "new_alert"]
        old_rows = {int(r["unit"]): r for r in reader}
    out.mkdir(parents=True)
    for key, path in original.items():
        (out / (key + ".json")).write_bytes(path.read_bytes())
    hashes = dict(frozen["decisions"])
    for name, choices in proposals.items():
        path = out / (name + ".json")
        save(
            path,
            {
                "mode": "explicit",
                "utterances_sha256": info["utterances"],
                "overrides": choices,
            },
        )
        hashes[name] = digest(path)
    np.savez(out / "scores.npz", **previous, boundary=p, blend=blend)
    rows = list(review_rows(parts, units, previous, proposals, p, blend, old_rows))
    # Internal repeats, alignment holes and local peaks followed by likely kept
    # speech need an audition, even if there is no automatic suffix cut.
    interior = set()
    for i, a, b in groups(units):
        for signal in (p, previous["multimodal"], previous["verifier"]):
            if b - a > 1 and np.any(
                (signal[a : b - 1] >= 0.5) & (signal[a + 1 : b] < 0.1)
            ):
                interior.add(i)
    with (out / "interior.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            row
            for row in rows
            if int(row["unit"]) in interior
            or row["internal_repeats"] != "[]"
            or row["alignment_alerts"] != "[]"
        )
    with (out / "review.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    save(
        out / "frozen.json",
        {
            **frozen,
            "boundaries": digest(model / "boundaries.json"),
            "verified": digest(verified / "frozen.json"),
            "prosody": digest(prosody / "prosody.json"),
            "feedback_sources": sorted(sources - {frozen["training_source"]}),
            "decisions": hashes,
            "scores": digest(out / "scores.npz"),
            "review": digest(out / "review.csv"),
            "interior": digest(out / "interior.csv"),
            **({"blend_threshold": blend_threshold} if blend_threshold != 0.5 else {}),
        },
    )
    print({name: len(choices) for name, choices in proposals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, fields in [
        ("fit", ("job", "out")),
        ("predict", ("utterances", "verified", "model", "out")),
    ]:
        child = sub.add_parser(name)
        for field in ("folder", "second", "prosody", *fields):
            child.add_argument(field, type=Path)
        if name == "predict":
            child.add_argument(
                "--blend-threshold",
                type=float,
                default=0.5,
                help="Threshold of boundary-blend. 0.5 reproduces 03 and 04",
            )
        if name == "fit":
            child.add_argument(
                "--human",
                type=Path,
                help="Unit labels from partial_reference (0 keep, 1 cut, -1 unknown)",
            )
    args = vars(parser.parse_args())
    (fit if args.pop("mode") == "fit" else predict)(**args)
