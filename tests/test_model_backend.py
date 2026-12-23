"""The model runs without mlx: numpy inference, the torch port's pieces, engine choice."""

import hashlib
import importlib.util
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import erf

from narracut.asr import backend
from narracut.asr.cohere_torch import dequantize
from narracut.learning import model, setup


def write_safetensors(path, weights):
    header, body = {}, b""
    for name, value in weights.items():
        data = np.ascontiguousarray(value, np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(value.shape), "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + body)


def naive(w, x):
    """The Editor written out step by step, to check the vectorized forward."""
    gelu = lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2)))
    if "audio.weight" in w:
        h = gelu(x[:, 31:] @ w["audio.weight"].T + w["audio.bias"])
        x = np.concatenate([x[:, :31], h], axis=1)
    x = x @ w["input.weight"].T + w["input.bias"]
    for i, d in enumerate(model.DILATIONS):
        mu, var = x.mean(1, keepdims=True), x.var(1, keepdims=True)
        n = (x - mu) / np.sqrt(var + 1e-5) * w[f"norms.{i}.weight"] + w[f"norms.{i}.bias"]
        y = np.tile(w[f"layers.{i}.bias"], (len(x), 1))
        for t in range(len(x)):
            for k in range(3):
                s = t + (k - 1) * d
                if 0 <= s < len(x):
                    y[t] += w[f"layers.{i}.weight"][:, k, :] @ n[s]
        x = x + gelu(y)
    return (x @ w["out.weight"].T + w["out.bias"])[:, 0]


class NumpyEditor(unittest.TestCase):
    def test_frozen_weights_run_without_mlx(self):
        rng = np.random.default_rng(1)
        for width in (25, 40):
            w = {"input.weight": rng.normal(size=(48, 47 if width > 31 else width)), "input.bias": rng.normal(size=48),
                 "out.weight": rng.normal(size=(1, 48)), "out.bias": rng.normal(size=1)}
            if width > 31:
                w |= {"audio.weight": rng.normal(size=(16, width - 31)), "audio.bias": rng.normal(size=16)}
            for i in range(5):
                w |= {f"layers.{i}.weight": rng.normal(size=(48, 3, 48)) * 0.1, f"layers.{i}.bias": rng.normal(size=48),
                      f"norms.{i}.weight": rng.normal(size=48), f"norms.{i}.bias": rng.normal(size=48)}
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "net.safetensors"
                write_safetensors(path, w)
                net = model.frozen(path)
            x = rng.normal(size=(70, width)).astype(np.float32)
            got = model.logits(net, x)
            self.assertEqual(got.shape, (70,))
            np.testing.assert_allclose(got, naive({k: v.astype(np.float32) for k, v in w.items()}, x), rtol=1e-4, atol=1e-3)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the torch model extra")
class TorchTraining(unittest.TestCase):
    def test_training_step_and_portable_checkpoint(self):
        from narracut.learning.torch_editor import trainer

        rng = np.random.default_rng(19)
        for width in (25, 40):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as tmp:
                x = rng.normal(size=(384, width)).astype(np.float32)
                y = rng.integers(-1, 2, size=len(x))
                net, step, validate = trainer(x, y, x[:70], 71)
                before = validate()
                net.train()
                step(np.arange(384).reshape(2, 192))
                expected = validate()
                self.assertFalse(np.array_equal(before, expected))
                path = Path(tmp) / "net.safetensors"
                net.save_weights(path)
                actual = model.logits(model.frozen(path), x[:70])
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


class TorchPortPieces(unittest.TestCase):
    def test_mlx_affine_quantization_unpacks_exactly(self):
        rng = np.random.default_rng(2)
        q = rng.integers(0, 256, size=(3, 128)).astype(np.uint32)
        packed = (q.reshape(3, -1, 4) << (np.arange(4, dtype=np.uint32) * 8)).sum(-1).astype(np.uint32)
        scales, biases = rng.normal(size=(3, 2)).astype(np.float32), rng.normal(size=(3, 2)).astype(np.float32)
        expected = q.reshape(3, 2, 64) * scales[..., None] + biases[..., None]
        np.testing.assert_allclose(dequantize(packed, scales, biases, 8, 64), expected.reshape(3, 128), rtol=1e-6)

    def test_states_from_the_torch_port_feed_models_trained_on_mlx(self):
        trained = {"weights": "a", "layers": [8, 18], "hop": 3840, "backend": "0.6.12"}
        port = {**trained, "backend": "torch-2.11.0+cu128+transformers-5.27.1"}
        self.assertTrue(backend.same_encoder(trained, trained))
        self.assertTrue(backend.same_encoder(trained, port))
        self.assertFalse(backend.same_encoder(trained, {**port, "weights": "b"}))
        self.assertFalse(backend.same_encoder(trained, {**trained, "backend": "0.7.0"}))

    def test_the_engine_can_be_forced(self):
        with patch.dict(os.environ, {"NARRACUT_ASR_BACKEND": "torch"}):
            self.assertEqual(backend.chosen(), "torch")
        with patch.dict(os.environ, {"NARRACUT_ASR_BACKEND": ""}), patch.object(backend.sys, "platform", "win32"):
            self.assertEqual(backend.chosen(), "torch")


class TrainedModelBundle(unittest.TestCase):
    def test_trained_models_travel_in_a_checked_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, dst = tmp / "a", tmp / "b"
            for entry in setup.TRAINED:
                path = src / entry
                if path.suffix == ".json":
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("{}")
                else:
                    path.mkdir(parents=True)
                    (path / "model.json").write_text(json.dumps({"entry": entry}))
            bundle = tmp / "pesos.zip"
            manifest = setup.pack(bundle, src)
            self.assertEqual(setup.unpack(bundle, dst), manifest)
            self.assertEqual((dst / "model-01" / "model.json").read_text(), (src / "model-01" / "model.json").read_text())
            # A changed file is refused.
            with zipfile.ZipFile(bundle) as z:
                items = {n: z.read(n) for n in z.namelist()}
            items["model-01/model.json"] = b"{}"
            with zipfile.ZipFile(bundle, "w") as z:
                for n, data in items.items():
                    z.writestr(n, data)
            with self.assertRaises(SystemExit):
                setup.unpack(bundle, tmp / "c")
            self.assertEqual(hashlib.sha256(b"x").hexdigest(), setup.sha256(_write(tmp / "x", b"x")))


def _write(path, data):
    path.write_bytes(data)
    return path


if __name__ == "__main__":
    unittest.main()
