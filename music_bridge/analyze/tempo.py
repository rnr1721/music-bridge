"""Tempo estimation from the onset envelope — inferred, not measured.

The onset envelope itself is measured: half-wave rectified spectral flux of
log-compressed magnitudes at a 5 ms hop. Log compression keeps loud low
bins from drowning the attacks of quieter instruments.

The choice of the best period is an inference. Autocorrelation peaks at a
beat, its subdivisions and its multiples are often of similar strength, so
the pick is weighted by a broad perceptual prior (log-normal around
120 BPM, one octave wide). The unweighted peaks are reported as candidates,
so a caller can always see what the prior changed.

FFTs run block by block: peak memory is bounded regardless of track length
(the 0.1 version held the whole spectrogram — about 1 GB for 5 minutes).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..model import Claim

HOP_S = 0.005
N_FFT = 1024
BLOCK_FRAMES = 2048          # frames per FFT block (~16 MB of float64)
LOG_COMPRESSION = 100.0      # log1p(C * |X|)
PRIOR_BPM = 120.0
PRIOR_OCTAVES = 1.0

METHOD = ("autocorrelation of log-compressed spectral-flux onset envelope "
          "(5 ms hop, 40-240 BPM), weighted by a log-normal tempo prior "
          "(120 BPM, 1 octave)")


def onset_envelope(samples: np.ndarray, sr: int,
                   hop_s: float = HOP_S, n_fft: int = N_FFT):
    """Return (flux, hop_s). flux[0] is 0; flux[i] compares frame i with i-1."""
    x = np.asarray(samples, dtype=np.float64)
    hop = max(1, int(round(hop_s * sr)))
    if len(x) < n_fft:
        x = np.concatenate([x, np.zeros(n_fft - len(x))])
    n_frames = 1 + (len(x) - n_fft) // hop
    window = np.hanning(n_fft)
    flux = np.zeros(n_frames)
    prev = None

    for start in range(0, n_frames, BLOCK_FRAMES):
        stop = min(start + BLOCK_FRAMES, n_frames)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(start, stop)[:, None]
        spec = np.log1p(LOG_COMPRESSION * np.abs(np.fft.rfft(x[idx] * window, axis=1)))

        if prev is None:
            diffs = np.maximum(np.diff(spec, axis=0), 0.0).sum(axis=1)
            flux[start + 1:stop] = diffs
        else:
            diffs = np.maximum(np.diff(np.vstack([prev, spec]), axis=0), 0.0).sum(axis=1)
            flux[start:stop] = diffs
        prev = spec[-1:]

    return flux, hop_s


def _autocorrelation(env: np.ndarray) -> np.ndarray:
    n = len(env)
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(env, size)
    ac = np.fft.irfft(spec * np.conj(spec), size)[:n]
    return ac / (ac[0] + 1e-12)


def _undefined(reason: str) -> Tuple[Claim, Claim]:
    return (
        Claim(0.0, "inferred", reason, 0.0),
        Claim([], "inferred", reason, 0.0),
    )


def estimate_tempo(samples: np.ndarray, sr: int,
                   bpm_min: float = 40.0, bpm_max: float = 240.0
                   ) -> Tuple[Claim, Claim]:
    """Return (tempo claim, alternatives claim)."""
    env, hop_s = onset_envelope(samples, sr)
    env = env - env.mean()
    if not np.any(np.abs(env) > 1e-9):
        return _undefined("no onsets detected (silence or steady tone); tempo undefined")

    ac = _autocorrelation(env)
    n = len(ac)

    lag_min = max(2, int(np.floor(60.0 / (bpm_max * hop_s))))
    lag_max = min(n - 2, int(np.ceil(60.0 / (bpm_min * hop_s))))
    if lag_max <= lag_min:
        return _undefined("too little audio for tempo estimation")

    lags = np.arange(lag_min, lag_max + 1)
    seg = ac[lags]
    bpms = 60.0 / (lags * hop_s)
    prior = np.exp(-0.5 * (np.log2(bpms / PRIOR_BPM) / PRIOR_OCTAVES) ** 2)

    # local maxima of the raw autocorrelation are the honest candidates
    is_peak = np.zeros(len(seg), dtype=bool)
    is_peak[1:-1] = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])
    if not is_peak.any():
        return _undefined("no periodicity found in the onset envelope")

    peak_idx = np.flatnonzero(is_peak)
    best_i = peak_idx[np.argmax(seg[peak_idx] * prior[peak_idx])]
    k = int(lags[best_i])

    # parabolic refinement around the chosen peak
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    denom = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    bpm = 60.0 / ((k + delta) * hop_s)

    peak = float(ac[k])
    base = float(np.mean(seg))
    confidence = float(np.clip((peak - base) / (abs(peak) + 1e-9), 0.0, 0.95))

    strongest = float(seg[peak_idx].max())
    top = []
    for i in peak_idx[np.argsort(seg[peak_idx])[::-1]]:
        if seg[i] < 0.25 * strongest:
            break
        b = float(bpms[i])
        if all(abs(b - t["bpm"]) / t["bpm"] > 0.04 for t in top):
            top.append({"bpm": round(b, 1), "strength": round(float(seg[i]), 3)})
        if len(top) >= 4:
            break

    tempo_claim = Claim(round(float(bpm), 1), "inferred", METHOD, round(confidence, 2))
    alternatives = Claim(
        top, "inferred",
        "local maxima of the same autocorrelation, unweighted, strongest first",
        round(confidence, 2),
    )
    return tempo_claim, alternatives
