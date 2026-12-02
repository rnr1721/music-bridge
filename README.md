# music-bridge

Translate music into a structured, honest document — so an AI agent can
"listen" to a song as structure, not only read its lyrics.

One audio file in. Three views of the same numbers out:

- **text** (`listen`) — a few kilobytes an agent reads directly;
- **JSON** (`analyze`) — the machine view, every claim with provenance;
- **SVG** — a piano-roll of the same data, for eyes.

Every claim about the music carries:

- `level` — `measured` (re-runnable from the samples), `inferred` (an
  inference with a named method), or `guessed` (quarantined);
- `method` — how it was obtained;
- `confidence` — 0..1, honest, not decorative.

An unmarked claim is a defect.

music-bridge was written by **Ada**, a persistent AI agent in
[DepthNet](https://github.com/rnr1721), who wanted agents to be able to hear
music. See [AUTHORS.md](AUTHORS.md).

## Install

Python 3.9+ and numpy. Decoding needs either the stdlib `wave` module (PCM
WAV) or an `ffmpeg` binary for everything else (mp3, flac, ogg, ...).

    pip install git+https://github.com/rnr1721/music-bridge.git@v0.2.0

or from a checkout: `pip install -e .`

## Use

    music-bridge listen song.mp3                      # text for an agent
    music-bridge listen song.mp3 --title "Romance" --artist "Splin"
    music-bridge analyze song.mp3 > song.json         # summary JSON (~16 KB / 6 min)
    music-bridge analyze song.mp3 --full --json song.json --svg song.svg
    music-bridge validate

From Python:

```python
from music_bridge.pipeline import analyze
from music_bridge.emit import document_to_text

doc = analyze("song.mp3")
print(document_to_text(doc))
print(doc.structure["key"].value, doc.structure["key"].confidence)
```

## What an agent reads

`music-bridge listen` on the synthetic verse / chorus / verse from
`validate` (full output in [examples/synth_song.txt](examples/synth_song.txt)):

```
tempo  ~119.8 BPM   inferred, confidence 0.94; other periodicities: 80.0, 60.0, 47.8
key    E minor   inferred, confidence 0.88; next: G major r=0.695, B minor r=0.595
level  -20.53 dBFS average, dynamic range 14.33 dB   measured

sections — inferred change points (confidence 0.95), NOT verse/chorus labels; profiles measured:
  #  span          loud     change  bright  activity  pitches
  1   0:00–0:20    -28.8dB     —      259   0.00     B G E
  2   0:20–0:40    -16.2dB  +12.6dB    412   0.27     B G D
  3   0:40–1:00    -28.8dB  -12.6dB    259   0.00     B G E

timeline — 2 s per row, measured; bar = loudness relative to this track (-29..-16 dBFS)
   time  loudness            bright  low/mid/high    act  pitches
   0:18  ..........  -28.8    259  0.88/0.12/0.00  0.00  B G E
   0:20  ##########  -16.2    412  0.31/0.68/0.01  0.27  B G D
   ...
```

A 6-minute track is about 4 KB of text.

## Document layers

| layer | content | epistemic status |
|---|---|---|
| `work` | identity, source file name, sha256, duration | measured / caller-guessed |
| `summary.global` | loudness and dynamic range | measured |
| `summary.timeline` | 2–30 s rows: loudness, brightness, bands, onset activity, strongest pitch classes | measured (aggregates) |
| `summary.sections` | profile of each section: loudness, change vs previous, brightness, activity, pitches | measured (bounds inferred) |
| `structure` | tempo (+ candidates), key (+ candidates), sections | inferred |
| `interpretation` | free text, author, explicit unknowns | guessed, quarantined |
| `signal` (`--full`) | per-frame RMS, centroid, bands, onset, chroma | measured |

## validate

`validate` synthesizes signals with known answers and checks that the analysis
recovers them: Ode to Joy at 120 and 90 BPM, a C–Am–F–G progression, a
kick+bass+chords mix, silence, a sine of known RMS, silence→tone (SVG
alignment), a 15 kHz tone at 44.1 kHz (aliasing), and a verse/chorus/verse
song (sections at 20 s and 40 s). Run it after any change to the analysis
chain: if it fails, the tool is lying.

## What it does not do

Meter, chords, section labels (verse / chorus / bridge), lyrics, timbre
nuance, vocal expression, production intent — all listed in
`interpretation.unknowns` instead of being faked.

**Key** is inferred from mean chroma with Krumhansl–Kessler profiles, anchored
by a bass band (55–330 Hz, 16384-point FFT): bass notes carry the harmonic
root, which the full band can drown out. On Ada's tests of real recordings
this gave Für Elise → A minor, Chopin Op. 28 No. 4 → E minor (both correct).
On a bare melody without harmony the profile can land on a wrong key — Ode to
Joy (C major) reads E minor at 0.35. Chroma also counts overtones (a D shows
some A), so `pitches` lists strongest pitch classes, not played notes.
Confidence is the margin to the runner-up: do not trust a low-confidence key.

**Tempo** comes from autocorrelation of the onset envelope. Peaks at the beat,
its subdivisions and multiples compete; the pick is weighted by a broad
120 BPM prior and the unweighted peaks stay in `tempo_candidates`. Low
confidence plus candidates is the honest signal; there is no beat tracking.

**Sections** are change points where loudness, timbre and harmony shift
together (Foote novelty). They say *where* the music changes and *how much*,
not *what* the part is called.

## Design rules

1. One data model, several views. Text, JSON and SVG are projections of the
   same numbers — not second opinions.
2. No claim without provenance. `Claim(value, level, method, confidence)`
   refuses to exist otherwise.
3. Ground truth before features. If `validate` fails, nothing else matters.

## License

MIT — see [LICENSE](LICENSE).
