"""Train on independent raw-only edit plans. The benchmark is a separate command."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from narracut import digest
from narracut.asr import backend
from narracut.audio.edit_map import job_metadata
from narracut.learning.features import load
from narracut.learning.feedback import supervised
from narracut.learning.model import Editor, columns, frozen, logits, standardize
from narracut.learning.policy import (
    decide,
    labels,
    metrics,
    threshold_for,
    with_human_labels,
)
from narracut.review.listen import save


def nll(t, z, y):
    return float(np.mean((np.logaddexp(0, z / t) - z / t * y)[y >= 0]))


def split(units):
    """Time-separated train, dev and calibration partitions with unused guard bands."""
    bounds = np.searchsorted(units[:, 0], (units[-1, 0] + 1) * np.array([0.68, 0.83]))
    left, right = map(int, bounds)
    if min(left, right - left, len(units) - right) < 512:
        raise ValueError("Recording too short for splits")
    return [
        slice(0, left - 128),
        slice(left + 128, right - 128),
        slice(right + 128, None),
    ]


def mlx_trainer(x, y, dev_x, seed):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn

    mx.random.seed(seed)
    net = Editor(x.shape[1])
    optimizer = optim.AdamW(learning_rate=0.002, weight_decay=0.02)

    def loss(model, inputs, targets):
        ll = nn.losses.binary_cross_entropy(
            model(inputs), mx.maximum(0, targets), reduction="none"
        )
        return mx.mean(ll * (targets >= 0))

    grad = nn.value_and_grad(net, loss)
    x, y = mx.array(x), mx.array(y, dtype=mx.float32)

    def step(indices):
        idx = mx.array(indices)
        _, grads = grad(net, x[idx], y[idx])
        optimizer.update(net, grads)
        mx.eval(net.parameters(), optimizer.state)

    return net, step, lambda: logits(net, dev_x)


def fit(x, y, dev_x, dev_y, dest, seed, additional):
    length = len(x)
    extra = []
    offset = length
    for features, target in additional:
        # Keep contexts from different recordings in separate training windows.
        pad = (-len(target)) % 192
        xx = np.pad(features, ((0, pad), (0, 0)))
        yy = np.pad(target, (0, pad), constant_values=-1)
        extra.extend(
            offset + j for j in range(0, len(yy), 192) if np.any(yy[j : j + 192] >= 0)
        )
        x = np.concatenate((x, xx))
        y = np.concatenate((y, yy))
        offset += len(yy)
    rng = np.random.default_rng(seed)
    trainer = mlx_trainer
    if backend.chosen() == backend.TORCH:
        from narracut.learning.torch_editor import trainer

    net, step, validate = trainer(x, y, dev_x, seed)
    known = dev_y >= 0
    best = np.inf
    for epoch in range(26):
        net.train()
        starts = np.arange(int(rng.integers(0, 192)), length - 192, 192)
        starts = rng.permutation(np.concatenate([starts, np.asarray(extra, dtype=int)]))
        for pos in range(0, len(starts), 12):
            step(starts[pos : pos + 12, None] + np.arange(192))
        z = validate()
        error = float(np.mean((np.logaddexp(0, z) - z * dev_y)[known]))
        if not np.isfinite(error):
            raise ValueError("Nonfinite validation loss")
        if error < best:
            best = error
            selected = epoch
            net.save_weights(str(dest))
        elif epoch >= selected + 5:
            break
    return frozen(dest), selected + 1, best


def train(folder, job, out, *, seeds=3, feedback=(), human=None):
    meta, units, x = load(folder)
    raw = job_metadata(job)
    plan = json.loads((job / "plan.json").read_text(encoding="utf-8"))
    if (
        not (job / "raw.json").is_file()
        or raw["source_sha256"] != meta["source"]
        or plan["asr_sha256"] != meta["utterances"]
    ):
        raise ValueError("Wrong training plan")
    if seeds < 1:
        raise ValueError("Expected at least one seed")
    truth, overrides = with_human_labels(labels(units, plan["spans"]), human)
    train, dev, cal = split(units)
    if any(len(np.unique(truth[s][truth[s] >= 0])) < 2 for s in [train, dev, cal]):
        raise ValueError("Both classes needed in each split")
    out.mkdir(parents=True)
    result = {
        "source": meta["source"],
        "supervision": "raw-only editorial decisions, not human verified"
        if overrides is None
        else "raw-only editorial decisions with recovered human labels where confirmed",
        **({"human_labels": overrides} if overrides else {}),
        "encoder": {k: meta[k] for k in ("weights", "layers", "hop", "backend")},
        "features": digest(folder / "features.json"),
        "plan": raw["plan_sha256"],
        "splits": [len(units[s]) for s in [train, dev, cal]],
        "variants": {},
    }
    extra = []
    result["feedback"] = {}
    for directory, sheet in feedback:
        enc, rows, features = load(directory)
        if enc["source"] == meta["source"] or enc["source"] in result["feedback"]:
            raise ValueError("Duplicate source in feedback")
        if not backend.same_encoder(result["encoder"], enc):
            raise ValueError("Different speech encoder")
        reviewed = supervised(sheet, enc, rows)
        extra.append((features, reviewed))
        result["feedback"][enc["source"]] = {
            "labels": digest(sheet),
            "observations": int((reviewed >= 0).sum()),
        }
    for name in ["timing_text", "multimodal"]:
        data = columns(x, name == "multimodal")
        mean = data[train].mean(0)
        std = data[train].std(0).clip(min=1e-5)
        values = standardize(data, mean, std)
        additional = [
            (standardize(columns(xx, name == "multimodal"), mean, std), yy)
            for xx, yy in extra
        ]
        stats = out / (name + ".npz")
        np.savez(stats, mean=mean, std=std)
        models = []
        scores = []
        for seed in range(seeds):
            path = out / f"{name}-{seed}.safetensors"
            net, epochs, best = fit(
                values[train],
                truth[train],
                values[dev],
                truth[dev],
                path,
                seed + 71,
                additional,
            )
            models.append(
                {
                    "file": path.name,
                    "sha256": digest(path),
                    "epochs": epochs,
                    "dev_nll": best,
                }
            )
            scores.append(logits(net, values[cal]))
            print(name, seed, epochs, best, flush=True)
        z = np.mean(scores, axis=0)
        y = truth[cal]

        temp = float(
            minimize_scalar(nll, args=(z, y), bounds=(0.4, 4), method="bounded").x
        )
        prob = expit(z / temp)
        strict = threshold_for(units[cal], y, prob)
        item = {
            "models": models,
            "stats": digest(stats),
            "temperature": temp,
            "strict": strict,
        }
        for mode, t in [("draft", 0.5), ("strict", strict)]:
            item[mode + "_calibration"] = metrics(
                units[cal], y, decide(units[cal], prob, t)[1]
            )
        print(
            name,
            item["strict"],
            item["draft_calibration"],
            item["strict_calibration"],
            flush=True,
        )
        result["variants"][name] = item
    save(out / "model.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "job", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument(
        "--feedback",
        action="append",
        nargs=2,
        type=Path,
        default=[],
        metavar=("FEATURES", "ANNOTATIONS"),
    )
    p.add_argument(
        "--human", type=Path, help="Unit labels from partial_reference for this plan"
    )
    train(**vars(p.parse_args()))
