"""Chroma and key estimation — chroma is measured, key is inferred.

Chroma is a measured projection of the spectrum onto 12 pitch classes
(energy per semitone class, L1-normalized per frame). The key is an
inference over that projection, using Krumhansl-Kessler profiles.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..model import Claim

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler key profiles, indexed from C
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

C4_HZ = 261.6255653005986

# Band limits for chroma. The full band carries the whole texture; the
# bass band (up to ~E4) carries the harmonic foundation and is a better
# cue for the tonic than a melody-heavy full-band average.
FULL_BAND = (55.0, 4000.0)
BASS_BAND = (55.0, 330.0)


BLOCK_FRAMES = 256
BASS_N_FFT = 16384  # ~1.35 Hz bins at 22.05 kHz: semitones near 55 Hz are ~3 Hz apart


def chroma_features(samples: np.ndarray, sr: int, hop_s: float = 0.25,
                    n_fft: int = 4096, fmin: float = FULL_BAND[0],
                    fmax: float = FULL_BAND[1]) -> Dict:
    """Per-frame chroma matrix, shape (n_frames, 12), rows sum to 1.

    Only spectral energy between fmin and fmax is projected onto pitch
    classes; pass BASS_BAND (and n_fft=BASS_N_FFT) for a harmonic-foundation
    view. FFTs run in blocks so memory stays bounded on long tracks.
    """
    x = np.asarray(samples, dtype=np.float64)
    hop = max(1, int(round(hop_s * sr)))
    if len(x) < n_fft:
        x = np.concatenate([x, np.zeros(n_fft - len(x))])
    n_frames = 1 + (len(x) - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    valid = (freqs >= fmin) & (freqs <= fmax)
    pitch_class = np.round(12.0 * np.log2(freqs[valid] / C4_HZ)).astype(int) % 12
    window = np.hanning(n_fft)

    chroma = np.zeros((n_frames, 12))
    for start in range(0, n_frames, BLOCK_FRAMES):
        stop = min(start + BLOCK_FRAMES, n_frames)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(start, stop)[:, None]
        mags = np.abs(np.fft.rfft(x[idx] * window, axis=1))[:, valid]
        for k in range(12):
            mask = pitch_class == k
            if mask.any():
                chroma[start:stop, k] = mags[:, mask].sum(axis=1)

    norm = chroma.sum(axis=1, keepdims=True)
    chroma = np.divide(chroma, norm, out=np.zeros_like(chroma), where=norm > 1e-12)

    return {
        "hop_s": hop_s,
        "n_fft": n_fft,
        "t": [round(i * hop_s, 3) for i in range(n_frames)],
        "chroma": chroma,
    }


def estimate_key(chroma_frames: np.ndarray,
                 bass_frames: Optional[np.ndarray] = None) -> Claim:
    """Best key by profile correlation over the mean chroma vector.

    When ``bass_frames`` is given, the correlation runs over the full
    chroma mean plus the bass-band mean, so the harmonic foundation
    anchors the tonic while the full band keeps the mode information.
    """
    mean = np.asarray(chroma_frames, dtype=np.float64).mean(axis=0)
    method = "Krumhansl-Kessler profile correlation over mean chroma"
    if bass_frames is not None:
        bass_mean = np.asarray(bass_frames, dtype=np.float64).mean(axis=0)
        if bass_mean.sum() > 1e-12:
            mean = mean + bass_mean
            method = ("Krumhansl-Kessler profile correlation over mean chroma "
                      "combined with bass-band chroma (55-330 Hz)")

    if mean.sum() <= 1e-12:
        return Claim("unknown", "inferred", "no pitched content detected", 0.0)

    scores = []
    for tonic in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            score = float(np.corrcoef(mean, np.roll(profile, tonic))[0, 1])
            scores.append((score, tonic, mode))
    scores.sort(key=lambda item: item[0], reverse=True)

    best, second = scores[0], scores[1]
    margin = best[0] - second[0]
    # Confidence is the margin to the runner-up, scaled so that a 0.15
    # correlation gap reads as near-certain. A near-tie reads near 0 —
    # unlike 0.1, which started every estimate at 0.5.
    confidence = float(np.clip(margin / 0.15, 0.0, 0.95))
    return Claim(
        f"{PITCH_NAMES[best[1]]} {best[2]}",
        "inferred",
        f"{method}; confidence = (r1 - r2) / 0.15 with "
        f"r1={best[0]:.3f} ({PITCH_NAMES[best[1]]} {best[2]}), "
        f"r2={second[0]:.3f} ({PITCH_NAMES[second[1]]} {second[2]})",
        round(confidence, 2),
    )


def key_candidates(chroma_frames: np.ndarray,
                   bass_frames: Optional[np.ndarray] = None, top: int = 3) -> Claim:
    """The best `top` keys with their correlation r, strongest first."""
    mean = np.asarray(chroma_frames, dtype=np.float64).mean(axis=0)
    if bass_frames is not None:
        bass_mean = np.asarray(bass_frames, dtype=np.float64).mean(axis=0)
        if bass_mean.sum() > 1e-12:
            mean = mean + bass_mean
    if mean.sum() <= 1e-12:
        return Claim([], "inferred", "no pitched content detected", 0.0)

    scores = []
    for tonic in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            r = float(np.corrcoef(mean, np.roll(profile, tonic))[0, 1])
            scores.append((r, f"{PITCH_NAMES[tonic]} {mode}"))
    scores.sort(reverse=True)
    return Claim(
        [{"key": name, "r": round(r, 3)} for r, name in scores[:top]],
        "inferred",
        "Krumhansl-Kessler correlations of the same chroma vector, strongest first "
        "(the numbers are exact; which key is right is what `key` estimates)",
        1.0,
    )
