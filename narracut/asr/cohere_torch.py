"""Cohere Transcribe v2 in PyTorch, from the same 8-bit mlx checkpoint the Mac uses.

mlx only runs on Apple Silicon. Here `transformers`' own CohereAsrV2 model gets the
mlx-community weights dequantized (the identical numbers mlx computes with), the
frontend is `transformers`' feature extractor, and word timing is the numpy aligner
vendored from mlx-audio (`cohere_align`). The result matches mlx: encoder states at
cosine >= 0.999, word times within 10 ms, and the same greedy text except where two
tokens tie within rounding (mlx itself dithers its input there).

The model folder is the mlx one (model.safetensors, config.json, tokenizers,
processor_config.json), so the digests every run records stay the same.
"""

import json
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RATE = 16000
CHUNK, SEARCH, WINDOW = 35 * RATE, 5 * RATE, 1600  # mlx-audio's quiet-boundary chunking
RENAME = [
    ("model.decoder.proj.", "model.multi_modal_projector.linear."),
    ("word_timestamp_head.", "alignment_head.word_timestamp_head."),
    ("word_boundary_head.subframe_embeddings", "alignment_head.projector.subframe_embeddings"),
    ("word_boundary_head.encoder_projection.", "alignment_head.projector.encoder_projection."),
    ("word_boundary_head.mel_projection.", "alignment_head.projector.mel_projection."),
    ("word_boundary_head.", "alignment_head.word_boundary_head."),
]


def dequantize(packed, scales, biases, bits, group):
    """mlx affine quantization: values packed little-endian in uint32, one scale and bias per group."""
    per = 32 // bits
    shifts = np.arange(per, dtype=np.uint32) * bits
    values = (packed[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    values = values.reshape(packed.shape[0], -1).astype(np.float32)
    rows, cols = values.shape
    values = values.reshape(rows, cols // group, group)
    return (values * scales[..., None] + biases[..., None]).reshape(rows, cols)


def read(f, key):
    import torch

    t = f.get_tensor(key)
    if t.dtype == torch.uint32:
        return t.view(torch.int32).numpy().view(np.uint32)
    return t.float().numpy()


def load_network(path, dtype, device):
    import torch
    from safetensors import safe_open
    from transformers import CohereAsrV2Config, CohereAsrV2ForConditionalGeneration
    from transformers.initialization import no_init_weights

    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    quant = raw.pop("quantization", None)
    quant = raw.pop("quantization_config", None) or quant
    raw.pop("architectures", None)
    config = CohereAsrV2Config(**raw)
    with no_init_weights():
        net = CohereAsrV2ForConditionalGeneration(config)
    expected = net.state_dict()
    weights = {}
    with safe_open(path / "model.safetensors", "pt") as f:
        keys = set(f.keys())
        for key in sorted(keys):
            if key.endswith((".scales", ".biases")):
                continue
            value = read(f, key)
            stem = key.removesuffix(".weight")
            if stem + ".scales" in keys:
                value = dequantize(
                    value, read(f, stem + ".scales"), read(f, stem + ".biases"),
                    quant["bits"], quant["group_size"],
                )
            name = next((new + key[len(old):] for old, new in RENAME if key.startswith(old)), key)
            if name not in expected:
                raise ValueError(f"Unknown weight {key}")
            shape = tuple(expected[name].shape)
            if value.shape != shape and value.ndim == 3:  # mlx Conv1d (out, k, in)
                value = value.transpose(0, 2, 1)
            elif value.shape != shape and value.ndim == 4:  # mlx Conv2d (out, h, w, in)
                value = value.transpose(0, 3, 1, 2)
            if value.shape != shape:
                raise ValueError(f"{name}: {value.shape} != {shape}")
            weights[name] = torch.from_numpy(np.ascontiguousarray(value))
    if config.tie_word_embeddings:
        weights["proj_out.weight"] = weights["model.decoder.embed_tokens.weight"]
    for name in expected:
        if name.endswith("num_batches_tracked"):
            weights[name] = torch.zeros((), dtype=torch.long)
    net.load_state_dict(weights, strict=True)
    net = net.to(device=device, dtype=dtype).eval()
    net.alignment_head.float()  # the reference keeps both alignment heads in float32
    return net


def assign_timed_words(segments, timed):
    """mlx-audio's placement of timed words into their chunks."""
    for segment in segments:
        segment["words"] = []
    starts = [segment["start"] for segment in segments]
    for word, start, end in timed:
        index = max(0, bisect_right(starts, start) - 1)
        segment = segments[index]
        if index + 1 < len(segments) and start - segment["end"] > starts[index + 1] - start:
            segment = segments[index + 1]
        segment["words"].append(
            {"word": word, "text": word, "start": round(start, 2), "end": round(end, 2)}
        )


class Cohere:
    """The subset of mlx-audio's Cohere model NarraCut uses: `generate` and `states`."""

    def __init__(self, path, device=None, dtype=None):
        import torch
        from tokenizers import Tokenizer
        from transformers import CohereAsrFeatureExtractor

        path = Path(path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # mlx runs the encoder in bfloat16; on CPU float32 is faster and as close.
        self.dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.net = load_network(path, self.dtype, self.device)
        self.config = self.net.config
        self.frontend = CohereAsrFeatureExtractor.from_pretrained(path)
        processor = json.loads((path / "processor_config.json").read_text(encoding="utf-8"))
        self.timing = {
            "window": processor["word_boundary_window_frames"],
            "penalty": processor["word_boundary_penalty"],
            "min_duration": processor["word_boundary_min_duration_frames"],
        }
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        aligner = path / "alignment_tokenizer" / "tokenizer.json"
        self.alignment_tokenizer = Tokenizer.from_file(str(aligner)) if aligner.is_file() else None
        heads = self.config.alignment_head_config
        self.layers = [heads.word_timestamp_layer, heads.word_boundary_layer]
        self.hidden_size = self.config.encoder_config.hidden_size
        self.subsampling = self.config.encoder_config.subsampling_factor
        self.hop_length = self.frontend.hop_length

    def features(self, wave, dither=None):
        if dither is not None:
            self.frontend.dither = dither
        f = self.frontend(
            np.asarray(wave, np.float32), sampling_rate=RATE,
            return_tensors="pt", return_attention_mask=True,
        )
        return f["input_features"], f["attention_mask"].long()

    def encode(self, x, mask):
        import torch

        with torch.no_grad():
            return self.net.model.encoder(
                input_features=x.to(self.device, self.dtype),
                attention_mask=mask.to(self.device),
                output_hidden_states=True,
            )

    def states(self, wave):
        """Encoder states of the word timing and boundary layers, (frames, 2, hidden), undithered."""
        x, mask = self.features(wave, dither=0.0)
        hidden = self.encode(x, mask).hidden_states
        limit = -(-int(mask.sum()) // self.subsampling)
        emb = np.stack(
            [hidden[k + 1][0, :limit].float().cpu().numpy() for k in self.layers], axis=1
        )
        return emb, limit

    def prompt(self, language, mode):
        language = "unklang" if language in (None, "auto") else language
        text = f"<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{language}|>"
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return [self.config.decoder_start_token_id, *ids]

    def generate(self, audio, *, language="en", transcript_mode="verbatim",
                 max_tokens=1024, word_timestamps=False, **_):
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        from narracut.asr.cohere_align import (
            QUIET_EDGE_MIN_DURATION,
            ReferenceAligner,
            _detect_quiet_spans,
            _frame_rms,
        )

        wave = np.asarray(audio, np.float32)
        if wave.size == 0:
            return SimpleNamespace(text="", segments=[], unaligned_words=None, alignment_error=None)
        prompt = self.prompt(language, transcript_mode)
        budget = min(max_tokens, self.config.decoder_config.max_position_embeddings - len(prompt))
        if word_timestamps:
            aligner = ReferenceAligner(
                self.tokenizer, subsampling_factor=self.subsampling,
                alignment_tokenizer=self.alignment_tokenizer,
                hop_duration=self.hop_length / RATE, **self.timing,
            )
            chunks = []
        segments, position = [], 0
        while position < len(wave):
            end = min(position + CHUNK, len(wave))
            if end < len(wave):
                end = min(
                    range(end - SEARCH, end - WINDOW, WINDOW),
                    key=lambda i: float(np.mean(wave[i : i + WINDOW] ** 2)),
                )
            x, mask = self.features(wave[position:end], dither=0.0)  # deterministic
            encoded = self.encode(x, mask)
            with torch.no_grad():
                out = self.net.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=encoded.last_hidden_state),
                    attention_mask=mask.to(self.device),
                    decoder_input_ids=torch.tensor([prompt], device=self.device),
                    max_new_tokens=budget, do_sample=False, num_beams=1,
                )
            stop = {self.config.eos_token_id, self.config.pad_token_id}
            tokens = [t for t in out[0, len(prompt):].tolist() if t not in stop]
            text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            segment = {"start": position / RATE, "end": end / RATE, "text": text}
            if word_timestamps:
                length = int(mask.sum())
                with torch.no_grad():
                    logits = self.net.alignment_head(
                        tuple(h.float() for h in encoded.hidden_states),
                        x[:, :length].to(self.device).float(),
                    )
                samples = wave[position:end]
                chunks.append({
                    "ctc": logits.word_timestamp_logits[0, : -(-length // self.subsampling)].cpu().numpy(),
                    "boundary": logits.word_boundary_logits[0, :length].cpu().numpy(),
                    "length": length,
                    "offset": segment["start"],
                    "text": text,
                    "silence_spans": _detect_quiet_spans(samples, RATE),
                    "edge_silence_spans": _detect_quiet_spans(
                        samples, RATE, min_duration=QUIET_EDGE_MIN_DURATION
                    ),
                    "frame_rms": _frame_rms(samples, RATE),
                })
            segments.append(segment)
            position = end
        error = None
        if word_timestamps:
            words, missed, error = aligner.align_across(None, language, chunks)
            assign_timed_words(segments, words)
        return SimpleNamespace(
            text=" ".join(s["text"] for s in segments),
            segments=segments,
            unaligned_words=missed if word_timestamps else None,
            alignment_error=error or None,
        )
