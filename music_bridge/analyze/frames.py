"""Measured per-frame features — pure numpy, no external DSP libraries.

Everything here is level=measured: given the same decoded samples and the
same parameters, every number reproduces exactly. The method strings that
carry these numbers downstream must name the window and hop used.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

HOP_S = 0.1
N_FFT = 2048


def _frame_signal(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Split x into overlapping frames, shape (n_frames, n_fft)."""
    if len(x) < n_fft:
        x = np.concatenate([x, np.zeros(n_fft - len(x), dtype=x.dtype)])
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]


def frame_features(samples: np.ndarray, sr: int,
                   hop_s: float = HOP_S, n_fft: int = N_FFT) -> Dict:
    """Per-frame loudness, spectral shape and onset strength.

    Returns parallel columns (t, rms, centroid_hz, band_low/mid/high,
    onset) plus the parameters used. Bands are energy fractions of the
    frame total, so they describe timbre rather than loudness.
    """
    x = np.asarray(samples, dtype=np.float64)
    hop = max(1, int(round(hop_s * sr)))
    raw = _frame_signal(x, n_fft, hop)
    # RMS on the raw frame: the Hann window would under-read it by ~4 dB
    # (sqrt(3/8)), making frame RMS incomparable with the global RMS.
    rms = np.sqrt((raw ** 2).mean(axis=1))
    frames = raw * np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mag_sum = spec.sum(axis=1) + 1e-12
    centroid = (spec * freqs[None, :]).sum(axis=1) / mag_sum

    def band_energy(lo: float, hi: float) -> np.ndarray:
        mask = (freqs >= lo) & (freqs < hi)
        return (spec[:, mask] ** 2).sum(axis=1)

    e_total = band_energy(0.0, sr / 2.0 + 1.0) + 1e-12
    low = band_energy(0.0, 250.0) / e_total
    mid = band_energy(250.0, 2000.0) / e_total
    high = band_energy(2000.0, sr / 2.0 + 1.0) / e_total

    flux = np.zeros(len(spec))
    if len(spec) > 1:
        diff = np.diff(spec, axis=0)
        flux[1:] = np.maximum(diff, 0.0).sum(axis=1) / spec.shape[1]

    return {
        "hop_s": hop_s,
        "n_fft": n_fft,
        "t": (np.arange(len(rms)) * hop_s).tolist(),
        "rms": rms.tolist(),
        "centroid_hz": centroid.tolist(),
        "band_low": low.tolist(),
        "band_mid": mid.tolist(),
        "band_high": high.tolist(),
        "onset": flux.tolist(),
    }
