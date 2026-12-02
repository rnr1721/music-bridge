"""Assemble a music-bridge Document from an audio file.

Flow: decode -> measured frames -> inferred tempo/key -> Document.
Every layer keeps its provenance; nothing is silently promoted to fact.
"""
from __future__ import annotations

import os
from typing import Optional

from .analyze.basics import global_features
from .analyze.chroma import (BASS_BAND, PITCH_NAMES, chroma_features, estimate_key)
from .analyze.frames import frame_features
from .analyze.tempo import estimate_tempo
from .decode import decode
from .model import Claim, Document

UNKNOWNS = [
    "timbre nuance: not captured by RMS, centroid and coarse bands",
    "vocal expression: not modeled in v0",
    "production intent: not inferable from the signal alone",
    "meter: not detected in v0",
    "chords: not estimated in v0",
    "sections: not segmented in v0",
    "lyrics: not transcribed",
    "key ambiguity: melody-only excerpts without harmonic context can be "
    "ambiguous; confidence reflects the margin between candidate keys",
    "tempo ambiguity: the autocorrelation peak can be a subdivision or a "
    "multiple of the beat; when confidence is low, read tempo_candidates",
]


def _meta_claim(value, what: str):
    if value is None:
        return None
    return Claim(
        value=value,
        level="guessed",
        method=f"caller-provided {what}; not verified against any catalogue",
        confidence=0.5,
    )


def _rounded(values, digits: int = 6):
    return [round(float(v), digits) for v in values]


def analyze(path: str, title: Optional[str] = None, artist: Optional[str] = None,
            album: Optional[str] = None, year: Optional[int] = None,
            note: Optional[str] = None, author: Optional[str] = None,
            target_sr: int = 22050) -> Document:
    """Analyze one audio file into a Document."""
    audio = decode(path, target_sr=target_sr)
    frames = frame_features(audio.samples, audio.sample_rate)
    basics = global_features(audio.samples, frames["rms"])
    tempo, tempo_alternatives = estimate_tempo(audio.samples, audio.sample_rate)
    chroma = chroma_features(audio.samples, audio.sample_rate)
    bass_chroma = chroma_features(audio.samples, audio.sample_rate,
                                  fmax=BASS_BAND[1])
    key = estimate_key(chroma["chroma"], bass_chroma["chroma"])

    work = {
        "title": _meta_claim(title, "title"),
        "artist": _meta_claim(artist, "artist"),
        "album": _meta_claim(album, "album"),
        "year": _meta_claim(year, "year"),
        "duration_s": Claim(
            round(audio.duration_s, 3), "measured",
            f"decoded sample count / sample rate ({audio.backend} backend)", 1.0,
        ),
        "source": {
            "kind": "file",
            "path": os.path.abspath(audio.path),
            "sha256": audio.sha256,
            "sample_rate": audio.sample_rate,
            "channels": 1,
            "source_sample_rate": audio.source_sample_rate,
            "source_channels": audio.source_channels,
            "backend": audio.backend,
        },
    }

    frame_method = (
        f"numpy rFFT, {frames['n_fft']}-sample Hann window, "
        f"{frames['hop_s'] * 1000:.0f} ms hop"
    )
    signal = {
        "hop_s": frames["hop_s"],
        "n_frames": len(frames["t"]),
        "columns": {
            "t": Claim(_rounded(frames["t"], 3), "measured", "frame index * hop_s", 1.0),
            "rms": Claim(_rounded(frames["rms"]), "measured", frame_method + "; RMS per frame", 1.0),
            "centroid_hz": Claim(
                _rounded(frames["centroid_hz"]), "measured",
                frame_method + "; magnitude-weighted mean frequency", 1.0,
            ),
            "band_low": Claim(
                _rounded(frames["band_low"]), "measured",
                frame_method + "; energy fraction 0-250 Hz", 1.0,
            ),
            "band_mid": Claim(
                _rounded(frames["band_mid"]), "measured",
                frame_method + "; energy fraction 250-2000 Hz", 1.0,
            ),
            "band_high": Claim(
                _rounded(frames["band_high"]), "measured",
                frame_method + "; energy fraction 2000 Hz and above", 1.0,
            ),
            "onset": Claim(
                _rounded(frames["onset"]), "measured",
                frame_method + "; half-wave rectified spectral flux", 1.0,
            ),
        },
        "chroma": {
            "hop_s": chroma["hop_s"],
            "columns": {
                "t": Claim(chroma["t"], "measured", "frame index * hop_s", 1.0),
                **{
                    PITCH_NAMES[k]: Claim(
                        [round(float(v), 4) for v in chroma["chroma"][:, k]],
                        "measured",
                        f"FFT energy mapped to pitch class {PITCH_NAMES[k]}, "
                        "L1-normalized per frame",
                        1.0,
                    )
                    for k in range(12)
                },
            },
        },
        "global": {
            "rms": Claim(round(basics["rms"], 6), "measured",
                         "global RMS over decoded samples", 1.0),
            "rms_dbfs": Claim(round(basics["rms_dbfs"], 2), "measured",
                              "20*log10(global RMS), full scale = 1.0", 1.0),
            "dynamic_range_db": Claim(
                round(basics["dynamic_range_db"], 2), "measured",
                "95th minus 10th percentile of per-frame RMS, in dB", 1.0,
            ),
        },
    }

    structure = {
        "tempo_bpm": tempo,
        "tempo_candidates": tempo_alternatives,
        "key": key,
        "meter": None,
        "sections": [],
        "chords": [],
    }

    interpretation = {
        "text": note,
        "author": author,
        "unknowns": UNKNOWNS,
    }

    return Document(work=work, signal=signal, structure=structure,
                    interpretation=interpretation)