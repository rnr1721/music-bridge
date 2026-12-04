"""Ground-truth self-checks: synthesize signals with known answers and
verify the analysis recovers them.

If this fails, the tool is lying. Run it after every change to the
analysis chain: python -m music_bridge validate

0.1 checks (Ada): tempo, key, mix, silence, document.
0.2 checks: true RMS, SVG time alignment, anti-aliasing, sections,
compact output.
"""
from __future__ import annotations
import re

import tempfile
import wave
from pathlib import Path

import numpy as np

from .analyze.basics import global_features
from .analyze.chroma import BASS_BAND, BASS_N_FFT, chroma_features, estimate_key
from .analyze.tempo import estimate_tempo
from .analyze.frames import frame_features
from .analyze.summary import describe_sections
from .decode import decode
from .model import Claim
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


def synth_song() -> np.ndarray:
    """Quiet verse (20 s) -> loud chorus (20 s) -> quiet verse (20 s).

    Verse: soft sustained E-minor chords, no drums. Chorus: G-major chords,
    bass, kick and hats at 120 BPM, about 14 dB louder and brighter.
    Ground truth for sections: boundaries at 20 s and 40 s.
    """
    def verse(seconds: float) -> np.ndarray:
        em = [164.81, 196.00, 246.94]
        out = np.concatenate([_chord(em, 2.0, amp=0.05) for _ in range(int(seconds / 2))])
        return out

    def chorus(seconds: float) -> np.ndarray:
        bars = int(seconds / 2)
        g = [196.00, 246.94, 293.66, 392.00, 493.88]
        mix = np.concatenate([_chord(g, 2.0, amp=0.14) for _ in range(bars)])
        beat = 0.5
        for k in range(int(seconds / beat)):
            start = int(round(k * beat * SR))
            length = int(0.12 * SR)
            t = np.arange(length) / SR
            mix[start:start + length] += 0.7 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 30)
        rng = np.random.default_rng(11)
        for k in range(int(seconds / (beat / 2))):
            start = int(round(k * beat / 2 * SR))
            length = int(0.03 * SR)
            mix[start:start + length] += 0.25 * rng.standard_normal(length) * np.exp(
                -np.arange(length) / SR * 120)
        return mix

    song = np.concatenate([verse(20.0), chorus(20.0), verse(20.0)])
    return song / max(1.0, float(np.max(np.abs(song))) * 1.1)


def synth_build() -> np.ndarray:
    """Quiet (40 s) -> steady 24 dB rise (100 s) -> loud (40 s).

    Ground truth: one sustained build from 40 s to 140 s with no sharp
    boundary inside it — change points alone cannot see it.
    """
    total = 180.0
    t = np.arange(int(total * SR)) / SR
    db = np.full_like(t, -36.0)
    ramp = (t >= 40.0) & (t < 140.0)
    db[ramp] = -36.0 + 24.0 * (t[ramp] - 40.0) / 100.0
    db[t >= 140.0] = -12.0
    carrier = (np.sin(2 * np.pi * 220.00 * t)
               + np.sin(2 * np.pi * 277.18 * t)
               + np.sin(2 * np.pi * 329.63 * t)) / 3.0
    return (10.0 ** (db / 20.0)) * carrier


def synth_build_oscillating() -> np.ndarray:
    """Quiet (40 s) -> 24 dB rise (100 s) with a +-3 dB wobble -> loud (40 s).

    The shape a real song has: it climbs while everything inside it moves,
    so no single monotone stretch travels the whole way. A method that only
    follows straight runs misses this; the window-trend method must catch it.
    """
    total = 180.0
    t = np.arange(int(total * SR)) / SR
    db = np.full_like(t, -36.0)
    ramp = (t >= 40.0) & (t < 140.0)
    db[ramp] = -36.0 + 24.0 * (t[ramp] - 40.0) / 100.0
    db[t >= 140.0] = -12.0
    db = db + 3.0 * np.sin(2 * np.pi * t / 9.0)
    carrier = (np.sin(2 * np.pi * 220.00 * t)
               + np.sin(2 * np.pi * 277.18 * t)
               + np.sin(2 * np.pi * 329.63 * t)) / 3.0
    return (10.0 ** (db / 20.0)) * carrier


def synth_wobble() -> np.ndarray:
    """140 s of +-8 dB oscillation around a flat mean: nothing travels.

    Ground truth: zero developments. A method that finds a build here is
    inventing form in noise, and would do the same on a real track.
    """
    total = 140.0
    t = np.arange(int(total * SR)) / SR
    db = -24.0 + 8.0 * np.sin(2 * np.pi * t / 17.0)
    carrier = (np.sin(2 * np.pi * 220.00 * t)
               + np.sin(2 * np.pi * 277.18 * t)
               + np.sin(2 * np.pi * 329.63 * t)) / 3.0
    return (10.0 ** (db / 20.0)) * carrier


def _write_wav_rate(samples: np.ndarray, path: str, rate: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def run_checks(verbose: bool = True) -> bool:
    from .emit import document_to_svg, document_to_text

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
                               n_fft=BASS_N_FFT, fmax=BASS_BAND[1])
        key = estimate_key(chroma["chroma"], bass["chroma"])
        ok = key.value == "C major"
        results.append(("key", f"C-Am-F-G synth -> {key.value} ({key.confidence})", ok))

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
        d = doc.to_dict(full=True)
        duration_ok = (d["work"]["duration_s"]["level"] == "measured"
                       and d["work"]["duration_s"]["value"] > 0)
        frames_ok = d["signal"]["n_frames"] > 0
        results.append(("document", f"frames={d['signal']['n_frames']}, "
                                    f"duration={d['work']['duration_s']['value']} s",
                        duration_ok and frames_ok))

        # 0.2: frame RMS is the true RMS (a 0.5-amplitude sine reads 0.354)
        tone = 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(int(3.0 * SR)) / SR)
        p = Path(td) / "tone.wav"
        _write_wav(tone, str(p))
        doc = analyze(str(p))
        frame_rms = float(np.median(doc.signal["columns"]["rms"].value))
        global_rms = float(doc.signal["global"]["rms"].value)
        ok = abs(frame_rms - 0.3536) < 0.005 and abs(global_rms - 0.3536) < 0.005
        results.append(("true rms", f"0.5 sine -> frame {frame_rms:.4f}, global {global_rms:.4f} "
                                    f"(expect 0.3536)", ok))

        # 0.2: the SVG loudness line spans the whole track, not its first 40%
        half = np.concatenate([np.zeros(int(4.0 * SR)), tone[:int(4.0 * SR)]])
        p = Path(td) / "half.wav"
        _write_wav(half, str(p))
        svg = document_to_svg(analyze(str(p)))
        pts = svg.split('<polyline points="')[1].split('"')[0].split()
        ys = [float(pt.split(",")[1]) for pt in pts]
        n = len(ys)
        first, last = np.mean(ys[: n // 3]), np.mean(ys[-n // 3:])
        ok = last < first - 10  # SVG y grows downward: loud = smaller y
        results.append(("svg rms", f"silence->tone: first third y={first:.0f}, "
                                   f"last third y={last:.0f}", ok))

        # 0.2: no aliasing when a 44.1 kHz WAV is decimated to 22.05 kHz
        hi = 0.5 * np.sin(2 * np.pi * 15000.0 * np.arange(int(1.0 * 44100)) / 44100)
        p = Path(td) / "hiss.wav"
        _write_wav_rate(hi, str(p), 44100)
        audio = decode(str(p))
        core = audio.samples[1000:-1000]
        leak = float(np.sqrt(np.mean(core.astype(np.float64) ** 2)))
        ok = leak < 0.02
        results.append(("anti-alias", f"15 kHz tone at 44.1k -> rms {leak:.4f} after "
                                       f"decimation (expect ~0)", ok))

        # 0.2: sections find verse | chorus | verse at 20 s and 40 s
        p = Path(td) / "song.wav"
        _write_wav(synth_song(), str(p))
        doc = analyze(str(p))
        bounds = [s["start"] for s in doc.structure["sections"].value[1:]]
        ok = (len(bounds) == 2 and abs(bounds[0] - 20.0) <= 2.0 and abs(bounds[1] - 40.0) <= 2.0)
        results.append(("sections", f"verse/chorus/verse synth -> boundaries {bounds} "
                                    f"(expect ~[20, 40])", ok))

        profile = doc.summary["sections"].value
        ok = len(profile) == 3 and profile[1]["delta_db"] is not None and profile[1]["delta_db"] > 6
        results.append(("section profile",
                        f"chorus vs verse: {profile[1]['delta_db'] if len(profile) > 1 else None} dB",
                        ok))

        text = document_to_text(doc)
        ok = len(text.encode("utf-8")) < 8000 and "NOT verse/chorus" in text
        results.append(("listen text", f"{len(text.encode('utf-8'))} bytes for 60 s", ok))

        m = re.search(r"pair: (\S+ \S+) r=([\d.]+) vs (\S+ \S+) r=([\d.]+) "
                      r"\(margin ([\d.]+)\)", text)
        conf = doc.structure["key"].confidence
        ok = (m is not None and float(m.group(2)) > float(m.group(4))
              and abs(float(m.group(5)) - conf * 0.15) < 0.002)
        results.append(("key pair line",
                        f"{m.group(1)} {m.group(2)} vs {m.group(3)} {m.group(4)}, "
                        f"margin {m.group(5)} == conf {conf} * 0.15" if m else
                        "pair line missing", ok))

        d = doc.to_dict()
        ok = "signal" not in d and "/" not in d["work"]["source"]["name"]
        results.append(("compact doc", "no signal layer by default, no absolute path", ok))

        # 0.2: a long build is a development, not a boundary
        p = Path(td) / "build.wav"
        _write_wav(synth_build(), str(p))
        bdoc = analyze(str(p))
        dev = bdoc.structure["developments"].value
        bounds = [s["start"] for s in bdoc.structure["sections"].value[1:]]
        if dev:
            d0 = dev[0]
            ok = (len(dev) == 1 and abs(d0["start"] - 40.0) <= 10.0
                  and abs(d0["end"] - 140.0) <= 10.0
                  and d0["direction"] == "rise" and d0["delta_db"] >= 18.0)
            detail = (f"40-140 s +24 dB ramp -> development {d0['start']:.0f}-"
                      f"{d0['end']:.0f} s, {d0['delta_db']:+.1f} dB, r² {d0['r2']:.2f}; "
                      f"section boundaries {bounds}")
        else:
            ok = False
            detail = f"40-140 s +24 dB ramp -> no development; boundaries {bounds}"
        results.append(("sustained build", detail, ok))

        # a build that climbs while it oscillates is still a build
        p = Path(td) / "build_osc.wav"
        _write_wav(synth_build_oscillating(), str(p))
        odoc = analyze(str(p))
        odev = odoc.structure["developments"].value
        ok = (len(odev) == 1 and odev[0]["direction"] == "rise"
              and odev[0]["delta_db"] >= 18.0
              and abs(odev[0]["start"] - 40.0) <= 12.0
              and abs(odev[0]["end"] - 140.0) <= 12.0)
        results.append(("oscillating build",
                        "40-140 s +24 dB ramp with +-3 dB wobble -> "
                        + (f"{len(odev)} dev, {odev[0]['start']:.0f}-{odev[0]['end']:.0f} s, "
                           f"{odev[0]['delta_db']:+.1f} dB, r2 {odev[0]['r2']:.2f}"
                           if odev else "no development"), ok))

        # wobble without net travel must not invent a development
        p = Path(td) / "wobble.wav"
        _write_wav(synth_wobble(), str(p))
        wdoc = analyze(str(p))
        wdev = wdoc.structure["developments"].value
        ok = len(wdev) == 0
        results.append(("wobble stays quiet",
                        "+-8 dB oscillation, flat mean -> "
                        + (f"{len(wdev)} dev, first {wdev[0]['start']:.0f}-{wdev[0]['end']:.0f} s "
                           f"{wdev[0]['delta_db']:+.1f} dB" if wdev else "no development"), ok))

    if verbose:
        # dynamic range must describe the music, not the file's padding:
        # 3 s of digital silence at head and tail must not change DR
        hop = int(SR * 0.1)
        core = synth_song()  # has real verse/chorus dynamics

        def _frames(x):
            n = len(x) // hop
            return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))

        pad = np.zeros(SR * 3)
        padded = np.concatenate([pad, core, pad])
        dr_core = global_features(core, _frames(core))["dynamic_range_db"]
        gp = global_features(padded, _frames(padded))
        fp_db = 20 * np.log10(_frames(padded) + 1e-9)
        ungated = float(np.percentile(fp_db, 95) - np.percentile(fp_db, 10))
        ok = (abs(gp["dynamic_range_db"] - dr_core) <= 1.0
              and gp["silent_frames"] > 0
              and ungated > dr_core + 2.0)  # gate changes the number
        results.append(("dr vs silence",
                        f"music {dr_core:.1f} dB; padded reads "
                        f"{gp['dynamic_range_db']:.1f} dB gated "
                        f"({gp['silent_frames']}/{gp['frame_count']} frames), "
                        f"{ungated:.1f} dB ungated", ok))

        # near-silence must say nothing: a quiet tail yields no pitches
        tone = np.sin(2 * np.pi * 440.0 * np.arange(int(2.0 * SR)) / SR)
        mix = np.concatenate([0.4 * tone, 1e-4 * tone])
        fr = frame_features(mix, SR)
        ch = chroma_features(mix, SR)
        split = Claim([{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 4.0}],
                      "inferred", "synthetic two-part split", 1.0)
        rows = describe_sections(split, fr, ch).value
        heard, unheard = rows[0], rows[1]
        ok = (bool(heard["pitches"]) and heard["silent"] is False
              and unheard["silent"] is True and unheard["pitches"] == []
              and isinstance(heard.get("trajectory"), dict))
        results.append(("section gate",
                        f"loud {heard['loud_dbfs']:.0f} dB -> "
                        f"{len(heard['pitches'])} pitches; quiet "
                        f"{unheard['loud_dbfs']:.0f} dB -> "
                        f"{len(unheard['pitches'])} pitches", ok))

        for name, detail, ok in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name:15s} {detail}")

    return all(ok for _, _, ok in results)


if __name__ == "__main__":
    raise SystemExit(0 if run_checks() else 1)
