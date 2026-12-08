"""The sRGB transfer curve (IEC 61966-2-1), shared by the grade and the film."""
from __future__ import annotations

import numpy as np


def to_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return np.where(v <= 0.04045, v / 12.92,
                    ((np.maximum(v, 0.0) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def from_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return np.where(v <= 0.0031308, v * 12.92,
                    1.055 * np.maximum(v, 0.0) ** (1.0 / 2.4) - 0.055).astype(np.float32)
