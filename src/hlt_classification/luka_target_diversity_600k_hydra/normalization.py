"""Streaming FP64 population moments over unique TRAIN rows, not draws."""
import numpy as np


class Moments:
    def __init__(self, width):
        self.count = 0
        self.mean = np.zeros(width, np.float64)
        self.m2 = np.zeros(width, np.float64)

    def update(self, value):
        x = np.asarray(value, np.float64)
        if x.ndim != 2 or x.shape[1:] != self.mean.shape or not np.isfinite(x).all():
            raise ValueError("Invalid normalization batch")
        n = len(x)
        if not n:
            return
        mean = x.mean(axis=0)
        centered = x - mean
        m2 = np.sum(centered * centered, axis=0)
        total = self.count + n
        delta = mean - self.mean
        self.m2 += m2 + delta * delta * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def finish(self):
        if not self.count:
            raise ValueError("Cannot fit moments without TRAIN observations")
        std = np.sqrt(np.maximum(self.m2 / self.count, 0.))
        return self.mean.copy(), np.maximum(std, .001), std < .001


def normalize(raw, mean, scale):
    raw, mean, scale = np.asarray(raw), np.asarray(mean), np.asarray(scale)
    if (raw.dtype != np.float32 or mean.dtype != np.float64 or scale.dtype != np.float64
            or raw.ndim != 2 or mean.shape != raw.shape[1:] or scale.shape != mean.shape
            or not all(np.isfinite(x).all() for x in (raw, mean, scale)) or np.any(scale < .001)):
        raise ValueError("Invalid raw target/moments")
    result = ((raw.astype(np.float64)-mean)/scale).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite standardized target")
    return result
