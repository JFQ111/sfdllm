"""重建审计的纯数值函数；不改变模型输入、幅值或相位。"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert, periodogram


def overlap_average(patches, stride, length):
    patches = np.asarray(patches, dtype=np.float64)
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int64)
    for i, patch in enumerate(patches):
        start = i * stride
        stop = min(start + len(patch), length)
        if stop <= start:
            break
        total[start:stop] += patch[: stop - start]
        count[start:stop] += 1
    if np.any(count == 0):
        raise ValueError("Reconstruction does not cover the full input window")
    return total / count


def envelope_spectrum(signal, sampling_rate):
    envelope = np.abs(hilbert(np.asarray(signal, dtype=np.float64)))
    return periodogram(
        envelope - envelope.mean(),
        fs=sampling_rate,
        window="hann",
        detrend=False,
        scaling="spectrum",
    )


def window_metrics(original, reconstructed, sampling_rate):
    x = np.asarray(original, dtype=np.float64)
    y = np.asarray(reconstructed, dtype=np.float64)
    denominator = np.dot(x, x)
    if denominator <= 1e-20:
        raise ValueError("Degenerate input window")
    _, sx = envelope_spectrum(x, sampling_rate)
    _, sy = envelope_spectrum(y, sampling_rate)
    spectral_denominator = np.linalg.norm(sx)
    return {
        "nrmse": float(np.sqrt(np.dot(y - x, y - x) / denominator)),
        "waveform_correlation": float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 1e-12 else 0.0,
        "reconstructed_to_input_rms": float(np.sqrt(np.dot(y, y) / denominator)),
        "envelope_relative_l2": float(np.linalg.norm(sy - sx) / spectral_denominator)
        if spectral_denominator > 1e-20
        else float("nan"),
    }
