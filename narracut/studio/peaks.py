"""Optional native reduction for zoomed waveform windows."""

import ctypes
import sysconfig
import sys
from pathlib import Path

import numpy as np


def load_native():
    name = {"darwin": "peaks.dylib", "win32": "peaks.dll"}.get(sys.platform)
    if not name:
        return None
    if sysconfig.get_platform() == "win-arm64":  # the process, not the machine (x64 runs emulated on ARM)
        name = "peaks-arm64.dll"
    try:
        fn = ctypes.CDLL(str(Path(__file__).with_name("native") / name)).sona_peaks
    except (OSError, AttributeError):
        return None
    size = ctypes.c_size_t
    fn.argtypes = [ctypes.c_void_p, size, size, ctypes.c_void_p, size]
    fn.restype = None
    return fn


_native = load_native()


def reduce_peaks(data, bins):
    if (
        data.ndim != 2
        or not data.size
        or type(bins) is not int
        or not 1 <= bins <= 5000
    ):
        raise ValueError("Intervalo de audio vacío.")
    if (
        _native
        and data.dtype == np.float32
        and data.flags.c_contiguous
        and data.flags.aligned
    ):
        result = np.empty(bins, dtype=np.float32)
        _native(data.ctypes.data, len(data), data.shape[1], result.ctypes.data, bins)
        return result
    values = np.abs(data).max(axis=1)
    return np.maximum.reduceat(
        values, np.arange(bins, dtype=np.int64) * len(values) // bins
    )
