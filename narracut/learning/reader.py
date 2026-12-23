"""A local editor that reads the whole raw: a long-context transformer tags every word.

    python -m narracut.learning.reader fit OUT --session FEATURES WORDS LABELS [--session ...]
    python -m narracut.learning.reader predict MODEL FEATURES WORDS OUT.npy

FEATURES is the `features/` folder of a run, WORDS its `palabras.json` or `utterances.json`
and LABELS one integer per unit of `features.npz` (-1 unknown, 0 keep, 1 cut), as written by
`corrections` and `partial_reference`. Each member of the ensemble is a fine-tuned
mmBERT-base that sees 600 or 1,200 words at once, with pauses written in the text, plus the
audio states and measurements the smaller models use.

`fit` first cross-validates over contiguous blocks of every session to find the thresholds,
then trains the members on everything. Three members take about 5.7 GB of a GPU. It needs
PyTorch with CUDA; nothing leaves the machine once the public encoder is downloaded.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ENCODER = "jhu-clsp/mmBERT-base"
MEMBERS = ({"seed": 0, "words": 600, "batch": 4}, {"seed": 1, "words": 600, "batch": 4},
           {"seed": 2, "words": 1200, "batch": 2})
EPOCHS, BLOCKS = 12, 4
RATE_ENCODER, RATE_HEAD = 5e-5, 1e-3
PAUSE = 0.3  # seconds; shorter gaps are not written
CUT_PRECISION, DOUBT_RECALL = 0.98, 0.97  # what the two thresholds aim for in validation
VERSION = 1


def read_words(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "words" in data:
        return [tuple(w) for w in data["words"]], data["rate"]
    return [tuple(w) for part in data["parts"] for w in part["words"]], 48000


def session(features, words, labels=None):
    """One recording: its words, their inputs and, for training, their labels."""
    listed, rate = read_words(words)
    with np.load(Path(features) / "features.npz") as z:
        units, x = z["units"], z["x"]
    states = np.load(Path(features) / "states.npy", mmap_mode="r")
    at = {(int(a), int(b)): i for i, (a, b) in enumerate(units[:, 2:4])}
    try:
        index = np.array([at[int(w[0]), int(w[1])] for w in listed])
    except KeyError as exc:
        raise ValueError("Las palabras no son las de esas características.") from exc
    times = np.array([w[:2] for w in listed], float) / rate
    y = np.full(len(listed), -1.0, np.float32)
    if labels is not None:
        known = np.load(labels)
        if len(known) != len(units):
            raise ValueError("Las etiquetas no son las de esas características.")
        y = known[index].astype(np.float32)
    return {
        "text": [str(w[2]).strip() for w in listed], "y": y,
        "gap": np.maximum(0, np.r_[0, times[1:, 0] - times[:-1, 1]]),
        "x": x[index].astype(np.float32),
        "states": np.asarray(states[index]).reshape(len(index), -1).astype(np.float32),
    }


def blocks(y, count=BLOCKS):
    """Contiguous stretches with the same number of labelled words."""
    known = np.flatnonzero(y >= 0)
    return [(int(part[0]), int(part[-1]) + 1) for part in np.array_split(known, count)]


def thresholds(p, y, precision=CUT_PRECISION, recall=DOUBT_RECALL):
    """The lowest probability that cuts with `precision`, and the one above which `recall`
    of the words a person cut are found, so whatever lies between is worth hearing."""
    order = np.argsort(-p, kind="stable")
    hits = np.cumsum(y[order] == 1)
    good = np.flatnonzero(hits / np.arange(1, len(order) + 1) >= precision)
    cut = float(p[order][good[-1]]) if len(good) else 1.01
    doubt = float(p[order][np.searchsorted(hits, recall * hits[-1])])
    return {"cut": cut, "doubt": min(cut, doubt),
            "recall": float(hits[good[-1]] / hits[-1]) if len(good) else 0.0}


def network(width_x, width_states):
    import torch
    from torch import nn
    from transformers import AutoModel

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(ENCODER, attn_implementation="sdpa", dtype=torch.float32)
            self.encoder.get_input_embeddings().weight.requires_grad_(False)
            width = 2 * self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(width)
            self.audio = nn.Sequential(nn.LayerNorm(width_states), nn.Dropout(0.3), nn.Linear(width_states, 64))
            self.measures = nn.Linear(width_x, 64)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(width + 128, 256), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(256, 1))

        def forward(self, b):
            h = self.encoder(input_ids=b["ids"], attention_mask=b["mask"]).last_hidden_state.float()
            row = torch.arange(len(h), device=h.device)[:, None]
            text = self.norm(torch.cat([h[row, b["first"]], h[row, b["last"]]], -1))
            side = torch.cat([self.measures(b["x"]), self.audio(b["states"])], -1)
            return self.head(torch.cat([text, side], -1)).squeeze(-1)

    return Reader()


class Trainer:
    """Tokens, windows and the optimisation of one ensemble member."""

    def __init__(self, sessions, scale=None):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER)
        self.sessions = sessions
        if scale is None:
            x = np.concatenate([s["x"] for s in sessions])
            scale = x.mean(0), x.std(0) + 1e-6
        self.scale = scale
        for s in sessions:
            marked = [(f" |{g:.1f}|" if g >= PAUSE else "") + " " + t for g, t in zip(s["gap"], s["text"])]
            s["ids"] = self.tokenizer(marked, add_special_tokens=False)["input_ids"]
            after = np.r_[s["gap"][1:], 0]
            s["inputs"] = np.c_[np.clip((s["x"] - scale[0]) / scale[1], -6, 6),
                                np.log1p(s["gap"]), np.log1p(after)].astype(np.float32)

    def batch(self, windows):
        torch = self.torch
        start = self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else self.tokenizer.bos_token_id
        rows = []
        for s, u, v in windows:
            ids, first, last = [start], [], []
            for word in s["ids"][u:v]:
                first.append(len(ids))
                ids += word
                last.append(max(first[-1], len(ids) - 1))
            rows.append((ids, first, last))
        long, wide = max(len(r[0]) for r in rows), max(v - u for _, u, v in windows)

        def padded(k, size, value=0):
            return torch.tensor([r[k] + [value] * (size - len(r[k])) for r in rows])

        def stacked(name, fill=0.0):
            shape = (len(windows), wide, *windows[0][0][name].shape[1:])
            out = np.full(shape, fill, np.float32)
            for n, (s, u, v) in enumerate(windows):
                out[n, : v - u] = s[name][u:v]
            return torch.from_numpy(out)

        out = {"ids": padded(0, long, self.tokenizer.pad_token_id or 0), "first": padded(1, wide),
               "last": padded(2, wide), "x": stacked("inputs"), "states": stacked("states"), "y": stacked("y", -1.0),
               "mask": torch.tensor([[1] * len(r[0]) + [0] * (long - len(r[0])) for r in rows])}
        return {k: v.to(self.device) for k, v in out.items()}

    def autocast(self):
        return self.torch.autocast(self.device, self.torch.bfloat16, enabled=self.device == "cuda")

    def fit(self, member, log=print):
        torch = self.torch
        torch.manual_seed(member["seed"])
        rng, started = np.random.default_rng(member["seed"]), time.time()
        net = network(self.sessions[0]["inputs"].shape[1], self.sessions[0]["states"].shape[1]).to(self.device)
        inner = [p for k, p in net.named_parameters() if p.requires_grad and k.startswith("encoder")]
        outer = [p for k, p in net.named_parameters() if not k.startswith("encoder")]
        optimiser = torch.optim.AdamW([{"params": inner, "lr": RATE_ENCODER}, {"params": outer, "lr": RATE_HEAD}],
                                      weight_decay=0.01)
        size, words = member["batch"], member["words"]

        def epoch():
            out = []
            for s in self.sessions:
                known = np.flatnonzero(s["y"] >= 0)
                for u in range(int(known[0]) - int(rng.integers(0, words)), int(known[-1]) + 1, words):
                    v, u = min(u + words, len(s["y"])), max(u, 0)
                    if (s["y"][u:v] >= 0).sum() > 20:
                        out.append((s, u, v))
            return [out[i] for i in rng.permutation(len(out))]

        total = EPOCHS * -(-len(epoch()) // size)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda n: min((n + 1) / (0.1 * total), max(0.02, (total - n) / (0.9 * total))))
        net.train()
        for _ in range(EPOCHS):
            windows = epoch()
            for k in range(0, len(windows), size):
                b = self.batch(windows[k : k + size])
                with self.autocast():
                    out = net(b)
                known = b["y"] >= 0
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float()[known], b["y"][known])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(inner + outer, 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad(set_to_none=True)
        log(f"  semilla {member['seed']}: pérdida {loss.item():.4f}, {time.time() - started:.0f} s")
        return net

    def logits(self, net, s, member):
        """Half-overlapping windows; a word weighs more the further it is from the edges."""
        words, n = member["words"], len(s["y"])
        total, weight = np.zeros(n), np.zeros(n)
        windows = [(s, u, min(u + words, n)) for u in range(0, max(1, n - words // 2), words // 2)]
        net.eval()
        with self.torch.no_grad(), self.autocast():
            for k in range(0, len(windows), member["batch"]):
                part = windows[k : k + member["batch"]]
                out = net(self.batch(part)).float().cpu().numpy()
                for (_, u, v), row in zip(part, out):
                    at = np.arange(v - u)
                    w = np.minimum(at, v - u - 1 - at) + 5.0
                    total[u:v] += w * row[: v - u]
                    weight[u:v] += w
        return total / weight


def probability(logits):
    return 1 / (1 + np.exp(-np.mean(logits, axis=0)))


def validate(trainer, log=print):
    """Out-of-fold probabilities: each block is predicted by members that never saw it."""
    truth = [s["y"].copy() for s in trainer.sessions]
    folds = [blocks(y) for y in truth]
    out = [np.full(len(y), np.nan) for y in truth]
    for k in range(BLOCKS):
        for s, y, parts in zip(trainer.sessions, truth, folds):
            s["y"] = y.copy()
            s["y"][slice(*parts[k])] = -1
        found = [[] for _ in truth]
        for member in MEMBERS:
            net = trainer.fit(member, log)
            for n, s in enumerate(trainer.sessions):
                found[n].append(trainer.logits(net, s, member))
            del net
            if trainer.device == "cuda":
                trainer.torch.cuda.empty_cache()
        for n, parts in enumerate(folds):
            out[n][slice(*parts[k])] = probability(found[n])[slice(*parts[k])]
        log(f"bloque {k + 1} de {BLOCKS}")
    for s, y in zip(trainer.sessions, truth):
        s["y"] = y
    return out


def fit(out, listed, log=print):
    from safetensors.torch import save_file

    out = Path(out)
    out.mkdir(parents=True)
    trainer = Trainer([session(*spec) for spec in listed])
    found = validate(trainer, log)
    p = np.concatenate([o[s["y"] >= 0] for o, s in zip(found, trainer.sessions)])
    y = np.concatenate([s["y"][s["y"] >= 0] for s in trainer.sessions])
    report = thresholds(p, y)
    log(json.dumps(report))
    for k, member in enumerate(MEMBERS):
        net = trainer.fit(member, log)
        save_file({n: v.half().cpu().contiguous() for n, v in net.state_dict().items()}, out / f"reader-{k}.safetensors")
        del net
    np.savez(out / "scale.npz", mean=trainer.scale[0], std=trainer.scale[1])
    manifest = {
        "version": VERSION, "encoder": ENCODER, "members": MEMBERS, "thresholds": report,
        "sessions": [{"words": int(len(s["y"])), "labelled": int((s["y"] >= 0).sum()), "cut": int((s["y"] == 1).sum()),
                      "labels": hashlib.sha256(Path(spec[2]).read_bytes()).hexdigest()}
                     for s, spec in zip(trainer.sessions, listed)],
    }
    (out / "reader.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def predict(model, features, words):
    """(probability of cutting each word, manifest)."""
    from safetensors.torch import load_file

    model = Path(model)
    manifest = json.loads((model / "reader.json").read_text(encoding="utf-8"))
    if manifest["version"] != VERSION or manifest["encoder"] != ENCODER:
        raise ValueError("El lector local es de otra versión.")
    with np.load(model / "scale.npz") as z:
        scale = z["mean"], z["std"]
    s = session(features, words)
    trainer, found = Trainer([s], scale), []
    for k, member in enumerate(manifest["members"]):
        net = network(s["inputs"].shape[1], s["states"].shape[1])
        net.load_state_dict({n: v.float() for n, v in load_file(model / f"reader-{k}.safetensors").items()})
        found.append(trainer.logits(net.to(trainer.device), s, member))
        del net
    return probability(found), manifest


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("out", type=Path)
    f.add_argument("--session", nargs=3, action="append", required=True, metavar=("FEATURES", "WORDS", "LABELS"))
    g = sub.add_parser("predict")
    for name in ("model", "features", "words", "out"):
        g.add_argument(name, type=Path)
    args = a.parse_args()
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    if args.cmd == "fit":
        fit(args.out, args.session, say)
    else:
        np.save(args.out, predict(args.model, args.features, args.words)[0])
