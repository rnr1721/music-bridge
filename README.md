# music-bridge

Translate music into a structured, honest document.

One audio file in — one JSON document out (optionally with an SVG piano-roll):
the same numbers in two views. The document is meant to be read by agents
and re-checked by anyone. Every claim about the music carries:

- `level` — `measured` (re-runnable from the samples), `inferred` (an inference
  with a named method), or `guessed` (quarantined);
- `method` — how it was obtained;
- `confidence` — 0..1.

An unmarked claim is a defect.

## Install

Requires Python 3.9+ and numpy. Decoding needs either the stdlib `wave`
module (PCM WAV) or an `ffmpeg` binary for everything else (mp3, flac, ogg...).

    pip install -e .

## Use

    music-bridge analyze song.mp3 --json song.json --svg song.svg
    music-bridge analyze song.mp3 > song.json
    music-bridge validate

`validate` synthesizes signals with known answers (Ode to Joy at 120 and
90 BPM, a C-Am-F-G progression, a kick+bass+chords mix, and silence) and checks
that the analysis recovers them. Run it after any change to the analysis chain:
if it fails, the tool is lying.

## Examples

`examples/ode_to_joy.{wav,json,svg}` — a synthesized melody committed as WAV.
`music-bridge analyze examples/ode_to_joy.wav` reproduces every measured and
inferred layer; `work.title` and `interpretation` were added by hand — they are
caller knowledge, not signal.

`examples/fur_elise.{json,svg}` — a real piano recording. The audio is not
committed (third-party performance); the sha256 in `work.source` pins exactly
what was analyzed. It demonstrates the bass-anchored key estimate.

## Document layers

| layer | content | epistemic status |
|---|---|---|
| `work` | identity, source file, sha256, duration | measured / caller-guessed |
| `signal` | per-frame RMS, spectral centroid, band fractions, onset strength, chroma; global loudness and dynamic range | measured |
| `structure` | tempo (with alternatives), key | inferred |
| `interpretation` | free text, author, explicit unknowns | guessed, quarantined |

## What v0 does not do

Meter, chords, sections, lyrics, timbre nuance, vocal expression, production
intent — all listed in `interpretation.unknowns` instead of being faked.

Key is inferred from mean chroma with Krumhansl-Kessler profiles,
anchored by a bass band (55-330 Hz): bass notes carry the harmonic root,
which the full band alone can drown out. On the Für Elise recording this
flips a wrong "E minor" (0.59) to "A minor" (0.63). On monophonic melodies,
without harmonic context, the profile match can land on a wrong key outright:
the bare C-major Ode to Joy reads "D minor" at 0.52. The confidence value
carries that uncertainty honestly — do not trust a low-confidence key.

Tempo comes from autocorrelation of the onset envelope. On music with a dense
subdivision the strongest peak can be a subdivision or a multiple of the beat:
Für Elise reads 215.3 BPM at 0.49, while the second candidate is 71.9 BPM —
the musically expected tempo. Low confidence plus `tempo_candidates` is the
honest signal; v0 does not do beat tracking.

## Design rules

1. One data model, two views. The SVG is a projection of the same numbers as
   the JSON — not a second opinion.
2. No claim without provenance. `Claim(value, level, method, confidence)`
   refuses to exist otherwise.
3. Ground truth before features. If `validate` fails, nothing else matters.