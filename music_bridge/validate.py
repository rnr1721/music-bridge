"""Ground-truth self-checks: synthesize signals with known answers and
verify the analysis recovers them.

If this fails, the tool is lying. Run it after every change to the
analysis chain: python -m music_bridge validate
"""
from __future__ import annotations

import tempfile
import wave
from pathlib import Path

import numpy as np

from .analyze.chroma import BASS_BAND, chroma_features, estimate_key
from .analyze.tempo import estimate_tempo
from .decode import decode
from .pipeline import analyze

SR = 22050
NOTE_HZ = {"C": 261.63, "D": 293.66, "E": 329.63, "F": 349.23, "G": 392.00}

# Ode to Joy, first phrase (Beethoven, public domain), C major
ODE = ["E", "E", "F", "G", "G", "F", "E", "D", "C", "C", "D", "E", "E", "D", "D"]

CHORDS = {
    "C": [261.63, 329.63, 392.00],
    "Am": [220.00, 261.63, 329.63],
    "F": [174.61, 220.00, 261.63],
    "G": [196.00, 246.94, 293.66],
}


def _envelope(n: int, attack: int, release: int) -> np.ndarray:
    env = np.ones(n)
    env[:attack] = np.linspace(0.0, 1.0, attack)
    env[-release:] *= np.linspace(1.0, 0.0, release)
    return env


def _tone(freq: float, dur: float, amp: float = 0.35) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * freq * t)
         + 0.5 * np.sin(2 * np.pi * 2 * freq * t)
         + 0.25 * np.sin(2 * np.pi * 3 * freq * t))
    return amp * x * _envelope(n, int(0.01 * SR), int(0.05 * SR))


def _chord(freqs, dur: float, amp: float = 0.2) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n) / SR
    x = np.zeros(n)
    for f in freqs:
        x += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t)
    return amp * x * _envelope(n, int(0.02 * SR), int(0.08 * SR))


def _write_wav(samples: np.ndarray, path: str) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def synth_ode(bpm: float) -> np.ndarray:
    beat = 60.0 / bpm
    durations = [beat] * 14 + [beat * 2.0]
    return np.concatenate([_tone(NOTE_HZ[n], d) for n, d in zip(ODE, durations)])


def synth_progression() -> np.ndarray:
    return np.concatenate([_chord(CHORDS[c], 1.0) for c in ["C", "Am", "F", "G"] * 2])


def synth_mix(bpm: float = 100.0) -> np.ndarray:
    """A crude four-part mix (kick, hats, bass, chords) — robustness probe."""
    beat = 60.0 / bpm
    n = int(round(beat * 8 * SR))
    mix = np.zeros(n)
    for k in range(8):  # kick on every beat
        start = int(round(k * beat * SR))
        length = int(0.12 * SR)
        t = np.arange(length) / SR
        mix[start:start + length] += 0.9 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 30)
    rng = np.random.default_rng(7)
    for k in range(16):  # hats on every half beat
        start = int(round(k * beat / 2 * SR))
        length = int(0.03 * SR)
        mix[start:start + length] += 0.2 * rng.standard_normal(length) * np.exp(
            -np.arange(length) / SR * 120)
    for bar, root in enumerate([65.41, 55.0, 43.65, 49.0]):  # C2 A1 F1 G1
        start = int(round(bar * beat * 2 * SR))
        length = int(round(beat * 2 * SR))
        t = np.arange(length) / SR
        mix[start:start + length] += 0.3 * np.sin(2 * np.pi * root * t)
    for bar, name in enumerate(["C", "Am", "F", "G"]):
        start = int(round(bar * beat * 2 * SR))
        length = int(round(beat * 2 * SR))
        chord = _chord(CHORDS[name], length / SR)
        mix[start:start + len(chord)] += chord
    return mix / max(1.0, float(np.max(np.abs(mix))) * 1.2)


def run_checks(verbose: bool = True) -> bool:
    results = []
    with tempfile.TemporaryDirectory() as td:
        for bpm in (120, 90):
            p = Path(td) / f"ode_{bpm}.wav"
            _write_wav(synth_ode(bpm), str(p))
            audio = decode(str(p))
            tempo, _alts = estimate_tempo(audio.samples, audio.sample_rate)
            ok = abs(float(tempo.value) - bpm) / bpm <= 0.03
            results.append((f"tempo {bpm}", f"synth {bpm} BPM -> {tempo.value} BPM", ok))

        p = Path(td) / "progression.wav"
        _write_wav(synth_progression(), str(p))
        audio = decode(str(p))
        chroma = chroma_features(audio.samples, audio.sample_rate)
        bass = chroma_features(audio.samples, audio.sample_rate,
                               fmax=BASS_BAND[1])
        key = estimate_key(chroma["chroma"], bass["chroma"])
        ok = key.value == "C major"
        results.append(("key", f"C-Am-F-G synth -> {key.value}", ok))

        p = Path(td) / "mix.wav"
        _write_wav(synth_mix(100.0), str(p))
        audio = decode(str(p))
        tempo, _alts = estimate_tempo(audio.samples, audio.sample_rate)
        ok = abs(float(tempo.value) - 100.0) / 100.0 <= 0.05
        results.append(("tempo mix", f"kick+bass+chords 100 BPM -> {tempo.value} BPM", ok))

        p = Path(td) / "silence.wav"
        _write_wav(np.zeros(int(2.0 * SR)), str(p))
        audio = decode(str(p))
        tempo, _alts = estimate_tempo(audio.samples, audio.sample_rate)
        ok = float(tempo.confidence) == 0.0
        results.append(("silence", f"silence -> tempo {tempo.value}, "
                                   f"confidence {tempo.confidence}", ok))

        doc = analyze(str(p), title="ground truth")
        d = doc.to_dict()
        duration_ok = (d["work"]["duration_s"]["level"] == "measured"
                       and d["work"]["duration_s"]["value"] > 0)
        frames_ok = d["signal"]["n_frames"] > 0
        results.append(("document", f"frames={d['signal']['n_frames']}, "
                                    f"duration={d['work']['duration_s']['value']} s", 
                        duration_ok and frames_ok))

    if verbose:
        for name, detail, ok in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name:12s} {detail}")
    return all(ok for _, _, ok in results)


if __name__ == "__main__":
    raise SystemExit(0 if run_checks() else 1)