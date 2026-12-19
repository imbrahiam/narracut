"""Measure a reference pair. Times use the start of each file as zero."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft


def analyze(path):
    levels, bands = [], []
    peak = rails = 0
    with sf.SoundFile(path) as f:
        assert f.samplerate == 48000 and f.subtype == "PCM_16"
        for x in f.blocks(960 * 2000, dtype="float32", always_2d=True):
            rails += int(np.count_nonzero((x == -1) | (x == 32767 / 32768)))
            peak = max(peak, float(np.max(np.abs(x))))
            y = x[: len(x) // 960 * 960, 0].reshape(-1, 960)
            levels.append(np.mean(y * y, axis=1))
            z = np.abs(rfft(y * np.hanning(960).astype("f")))[:, :160]
            bands.append(
                np.log(
                    0.004
                    + np.add.reduceat(
                        z, [2, 4, 6, 9, 13, 18, 24, 32, 42, 55, 72, 94, 122], axis=1
                    )
                )
            )
        info = {
            "seconds": f.frames / f.samplerate,
            "rate": f.samplerate,
            "channels": f.channels,
            "peak": peak,
            "rail_samples": rails,
        }
    p = np.concatenate(levels)
    db = 10 * np.log10(p + 1e-12)
    info.update(
        rms_dbfs=float(10 * np.log10(p.mean())),
        percentiles_dbfs=np.percentile(db, [5, 25, 50, 75, 95]).tolist(),
    )
    for threshold in [-55, -45, -35]:
        spans = np.diff(
            np.flatnonzero(np.diff(np.r_[False, db < threshold, False])).reshape(-1, 2)
        ).ravel()
        spans = spans[spans >= 10]
        info[str(threshold)] = {
            "runs_ge_200ms": len(spans),
            "seconds": float(spans.sum() / 50),
            "runs_ge_1s": int((spans >= 50).sum()),
        }
    return info, np.concatenate(bands)


if __name__ == "__main__":
    Path("work").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    report = {}
    for name in ["bruto", "LIMPIO"]:
        (path,) = Path("data/training").glob(f"*{name}.wav")
        report[name], bands = analyze(path)
        np.save(f"work/{name}.npy", bands)
        print(name, report[name], flush=True)
    Path("reports/profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
