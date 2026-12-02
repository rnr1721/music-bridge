"""Tempo estimation from the onset envelope — inferred, not measured.

The onset envelope itself is measured (spectral flux at a 5 ms hop).
The choice of the best period is an inference; the method string says so,
and alternative autocorrelation peaks are reported alongside.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..model import Claim

HOP_S = 0.005
N_FFT = 1024


def onset_envelope(samples: np.ndarray, sr: int,
                   hop_s: float = HOP_S, n_fft: int = N_FFT):
    """Half-wave rectified spectral flux at a fine hop, in frames/s units."""
    x = np.asarray(samples, dtype=np.float64)
    hop = max(1, int(round(hop_s * sr)))
    if len(x) < n_fft:
        x = np.concatenate([x, np.zeros(n_fft - len(x))])
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    flux = np.zeros(n_frames)
    if n_frames > 1:
        flux[1:] = np.maximum(np.diff(spec, axis=0), 0.0).sum(axis=1)
    return flux, hop_s


def _autocorrelation(env: np.ndarray) -> np.ndarray:
    n = len(env)
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(env, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    return ac / (ac[0] + 1e-12)


def estimate_tempo(samples: np.ndarray, sr: int,
                   bpm_min: float = 40.0, bpm_max: float = 240.0
                   ) -> Tuple[Claim, Claim]:
    """Return (tempo claim, alternatives claim)."""
    env, hop_s = onset_envelope(samples, sr)
    env = env - env.mean()
    if not np.any(env):
        return (
            Claim(0.0, "inferred",
                  "no onsets detected (silence or steady tone); tempo undefined", 0.0),
            Claim([], "inferred", "no onsets detected", 0.0),
        )
    ac = _autocorrelation(env)
    n = len(ac)

    lag_min = max(2, int(np.floor(60.0 / (bpm_max * hop_s))))
    lag_max = min(n - 2, int(np.ceil(60.0 / (bpm_min * hop_s))))
    if lag_max <= lag_min:
        return (
            Claim(0.0, "inferred", "too little audio for tempo estimation", 0.0),
            Claim([], "inferred", "too little audio for tempo estimation", 0.0),
        )

    seg = ac[lag_min:lag_max + 1]
    k = int(np.argmax(seg)) + lag_min

    # parabolic refinement around the chosen peak
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    period_s = (k + delta) * hop_s
    bpm = 60.0 / period_s

    peak = float(ac[k])
    base = float(np.mean(seg))
    confidence = float(np.clip((peak - base) / (peak + 1e-9), 0.0, 0.95))

    # alternative candidates: local maxima of the same autocorrelation
    candidates = []
    for i in range(1, len(seg) - 1):
        if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.25 * peak:
            candidates.append((float(seg[i]), 60.0 / ((i + lag_min) * hop_s)))
    candidates.sort(reverse=True)
    top = []
    for strength, bpm_i in candidates:
        if all(abs(bpm_i - b) / b > 0.04 for _, b in top):
            top.append((round(strength, 3), round(float(bpm_i), 1)))
        if len(top) >= 3:
            break

    tempo_claim = Claim(
        value=round(float(bpm), 1),
        level="inferred",
        method="autocorrelation of spectral-flux onset envelope (5 ms hop, 40-240 BPM)",
        confidence=round(confidence, 2),
    )
    alternatives = Claim(
        value=[{"bpm": b, "strength": s} for s, b in top],
        level="inferred",
        method="local maxima of the same autocorrelation",
        confidence=round(confidence, 2),
    )
    return tempo_claim, alternatives