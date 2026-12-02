"""music_bridge.decode — turn an audio file into float32 mono samples.

Backends, in order of preference:
  1. stdlib `wave` for .wav files (no external dependencies)
  2. ffmpeg binary via subprocess (anything ffmpeg can read)
If neither can read the file, DecodeError says exactly what is missing.

The decoder always returns mono float32 in [-1, 1] at TARGET_SR.
On the wave path, downsampling first applies a windowed-sinc low-pass
(cutoff 0.45 * target rate) so content above the new Nyquist does not fold
back into the spectrum, then interpolates linearly. ffmpeg does its own
resampling when it is the backend. The method string reported downstream must name
the backend actually used — that is provenance, not detail.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

TARGET_SR = 22050


class DecodeError(RuntimeError):
    """Raised when an audio file cannot be decoded."""


@dataclass
class Audio:
    samples: np.ndarray          # float32, mono, -1..1
    sample_rate: int             # == TARGET_SR after decode()
    path: str                    # as given by the caller; never written to documents
    sha256: str
    backend: str                 # "wave" or "ffmpeg"
    source_sample_rate: Optional[int] = None
    source_channels: Optional[int] = None

    @property
    def duration_s(self) -> float:
        return float(len(self.samples)) / float(self.sample_rate)


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _samples_from_wav(path: str):
    """Read a PCM WAV with stdlib only.

    Returns (mono float32 samples, source sample rate, source channels).
    Raises on formats the wave module cannot express (e.g. float WAV).
    """
    with wave.open(path, "rb") as wav:
        nch = wav.getnchannels()
        sw = wav.getsampwidth()
        sr = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    if sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise DecodeError(f"unsupported WAV sample width: {sw} bytes")

    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return x.astype(np.float32), sr, nch


def _lowpass(x: np.ndarray, cutoff: float, taps: int = 101) -> np.ndarray:
    """Windowed-sinc FIR low-pass; cutoff in cycles/sample (0..0.5)."""
    n = np.arange(taps) - (taps - 1) / 2.0
    h = np.sinc(2.0 * cutoff * n) * np.hamming(taps)
    h /= h.sum()
    return np.convolve(x, h, mode="same")


def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    if sr_out < sr_in:
        x = _lowpass(x.astype(np.float64), 0.45 * sr_out / sr_in)
    n_out = int(round(len(x) * sr_out / sr_in))
    if n_out <= 0:
        return x.astype(np.float32)
    t_out = np.linspace(0.0, len(x) - 1, n_out, dtype=np.float64)
    t_in = np.arange(len(x), dtype=np.float64)
    return np.interp(t_out, t_in, x).astype(np.float32)


def _probe(path: str):
    """Best-effort source sample rate and channel count via ffprobe."""
    if shutil.which("ffprobe") is None:
        return None, None
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
        sr_s, ch_s = out.split(",")[:2]
        return int(sr_s), int(ch_s)
    except Exception:
        return None, None


def _decode_with_ffmpeg(path: str, target_sr: int) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise DecodeError(
            "cannot decode this file: no ffmpeg binary and not a PCM WAV"
        )
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", path,
        "-f", "f32le", "-ac", "1", "-ar", str(target_sr), "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        tail = proc.stderr.decode("utf-8", "replace").strip()[-500:]
        raise DecodeError(f"ffmpeg failed for {path!r}: {tail}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def decode(path: str, target_sr: int = TARGET_SR) -> Audio:
    """Decode any supported audio file into mono float32 at target_sr."""
    p = Path(path)
    if not p.is_file():
        raise DecodeError(f"file not found: {path}")

    suffix = p.suffix.lower()
    errors: List[str] = []
    backend = None

    if suffix == ".wav":
        try:
            x, sr, nch = _samples_from_wav(str(p))
            backend = "wave"
        except Exception as exc:  # fall through to ffmpeg
            errors.append(f"wave backend failed: {exc}")

    if backend is None:
        source_sr, source_ch = _probe(str(p))
        try:
            x = _decode_with_ffmpeg(str(p), target_sr)
        except DecodeError as exc:
            raise DecodeError("; ".join(errors + [str(exc)])) from None
        sr, nch = source_sr, source_ch
        backend = "ffmpeg"

    if backend == "wave" and sr != target_sr:
        x = _resample_linear(x, sr, target_sr)

    if len(x) == 0:
        raise DecodeError(f"decoded zero samples from {path!r}; " + "; ".join(errors))

    return Audio(
        samples=x.astype(np.float32),
        sample_rate=target_sr,
        path=str(p),
        sha256=file_sha256(str(p)),
        backend=backend,
        source_sample_rate=sr,
        source_channels=nch,
    )
