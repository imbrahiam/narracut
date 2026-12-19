"""Choose the audio output device, remembered by name.

Device indices change when headphones or interfaces are plugged in, so the choice is
saved by name and resolved each time playback starts. A device that is gone falls back
to the system default.
"""

import json
from pathlib import Path

import numpy as np
import sounddevice as sd

FILE = Path.home() / ".narracut" / "studio" / "salida.json"


def volume():
    try:
        value = float(json.loads(FILE.read_text(encoding="utf-8")).get("volume", 1.0))
    except (OSError, ValueError, TypeError):
        value = 1.0
    return max(0.0, min(1.0, value))


def chosen():
    try:
        return json.loads(FILE.read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError):
        return None


def choose(name):
    """Save the device name, or None for the system default."""
    if name is not None and name not in {d["name"] for d in devices(refresh=False)}:
        raise ValueError("Esa salida de audio ya no está conectada.")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps({"name": name, "volume": volume()}), encoding="utf-8")
    return name


def set_volume(value):
    value = max(0.0, min(1.0, float(value)))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps({"name": chosen(), "volume": value}), encoding="utf-8")
    return value


def devices(refresh=True):
    """Output devices as [{name, channels, default}]. Refresh rescans the hardware,
    which PortAudio only does when it starts; call it only while nothing plays."""
    if refresh:
        try:
            sd._terminate()
            sd._initialize()
        except sd.PortAudioError:
            pass
    try:
        default = sd.default.device[1]
        listed = sd.query_devices()
    except sd.PortAudioError:
        return []
    # Windows and aggregate drivers often expose the same endpoint more than
    # once. Keep one row per name, preferring the system default.
    unique = {}
    for i, d in enumerate(listed):
        if d["max_output_channels"] <= 0:
            continue
        name = d["name"]
        row = {"name": name, "channels": d["max_output_channels"], "default": i == default}
        if name not in unique or row["default"]:
            unique[name] = row
    return list(unique.values())


def resolve(name=None):
    """(device index or None for the default, its output channels)."""
    name = chosen() if name is None else name
    try:
        listed = list(enumerate(sd.query_devices()))
        default = sd.default.device[1]
    except sd.PortAudioError:
        return None, 2
    for i, d in listed:
        if name and d["name"] == name and d["max_output_channels"] > 0:
            return i, d["max_output_channels"]
    for i, d in listed:
        if i == default:
            return None, d["max_output_channels"] or 2
    return None, 2


def fit(data, channels):
    """Match the source channels to the stream: mono is duplicated, missing channels
    stay silent and extra ones are averaged into the last channel."""
    have = data.shape[1]
    if have == channels:
        return data
    if have == 1:
        return data.repeat(channels, axis=1)
    if have < channels:
        out = np.zeros((len(data), channels), dtype=data.dtype)
        out[:, :have] = data
        return out
    if channels == 1:
        return data.mean(axis=1, keepdims=True)
    return np.concatenate((data[:, : channels - 1], data[:, channels - 1 :].mean(axis=1, keepdims=True)), axis=1)


def stream_channels(device_channels):
    """Stereo whenever the device has two outputs, so mono sources play in both ears."""
    return 2 if device_channels >= 2 else 1
