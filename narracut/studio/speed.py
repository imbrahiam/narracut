"""Faster listening that keeps the voice's pitch (streaming WSOLA)."""

import numpy as np

SPEEDS = (1.0, 1.25, 1.5, 1.75, 2.0)


class Stretch:
    """Feed blocks of audio, get them back `speed` times shorter at the same pitch.

    Each output frame overlaps the last by half; its input start is searched near
    the ideal one for the best match with how the previous frame continued, so
    voiced speech stays smooth."""

    def __init__(self, speed, rate, channels):
        n = max(64, int(rate * 0.03) // 2 * 2)
        self.n, self.hop = n, n // 2
        self.step = self.hop * speed
        self.delta = self.hop // 2
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)[:, None]
        self.buf = np.zeros((0, channels), np.float32)
        self.offset = 0  # absolute index of buf[0]
        self.ideal = 0.0
        self.prev = None
        self.tail = np.zeros((self.hop, channels), np.float32)

    def feed(self, data):
        self.buf = np.concatenate([self.buf, data.astype(np.float32, copy=False)])
        out = []
        n, hop, d = self.n, self.hop, self.delta
        while True:
            ideal = int(self.ideal)
            lo = max(ideal - d, self.offset)
            end = ideal + d + n
            if self.prev is not None:
                end = max(end, self.prev + hop + n)
            if end - self.offset > len(self.buf):
                break
            if self.prev is None:
                start = ideal
            else:
                t = self.prev + hop - self.offset
                template = self.buf[t:t + n].mean(axis=1)
                region = self.buf[lo - self.offset:ideal + d + n - self.offset].mean(axis=1)
                start = lo + int(np.argmax(np.correlate(region, template, "valid")))
            s = start - self.offset
            segment = self.buf[s:s + n] * self.window
            out.append(self.tail + segment[:hop])
            self.tail = segment[hop:]
            self.prev = start
            self.ideal += self.step
            drop = min(self.prev, int(self.ideal) - d) - self.offset
            if drop > 0:
                self.buf = self.buf[drop:]
                self.offset += drop
        if not out:
            return self.buf[:0]
        return np.concatenate(out)
