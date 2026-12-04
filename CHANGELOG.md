# Changelog

## 1.1.0 — 2026-12-04

Added
- `structure.developments`: sustained loudness motion as its own claim type.
  Per-second loudness, 15 s moving average, candidate spans of 20-600 s on a
  5 s grid; a span qualifies when its last 10 s sit >= 6 dB from its first
  10 s, the end stays >= 1 dB clear of the start's extreme, no internal
  retreat exceeds 6 dB, and the claim survives shifting both edges by +-10 s.
  Overlapping candidates merge into the span of strongest travel, then
  tighten to the plateau edges. A continuous build is not a boundary:
  change points cannot express it.
- `summary.timeline` rows carry the section's p95-normalised trajectory and a
  `silent` flag; silent sections make no pitch claims.
- `validate`: sustained build, oscillating build, wobble with no net travel,
  DR silence gate, section gate, key pair line (19 checks).

Fixed
- Key was presented as a single winner while the runner-up carried a
  different metric. The contested pair is now printed with both r and the
  margin; below 0.35 confidence it reads as undecided, to be read as a pair.
- Dynamic range counted digital silence (-120 dB head/tail), reporting 41 dB
  on a piece whose real dynamics are ~13 dB. Silence is excluded from DR.
- Pitch claims were made in near-silence from normalised chroma above a
  -80 dB gate (three real songs). Now gated at -50 dBFS and per section.

## 0.2.0 — 2026-12-02

Added
- `summary` layer: a coarse timeline (2–30 s rows) of loudness, brightness,
  bands, onset activity and strongest pitch classes; measured section profiles.
- `structure.sections`: change points from Foote novelty (inferred; not
  verse/chorus labels). Drawn as dashed lines in the SVG.
- `structure.key_candidates`: top keys with their correlation r.
- `music-bridge listen FILE`: compact text view for agents (~4 KB for 6 min).
- `--full` for the per-frame signal layer; `--step`; `--version`.
- `validate`: 7 new ground-truth checks (13 total).

Fixed
- SVG: the RMS line was pooled with chroma indices on a different hop and
  showed only the first ~40 % of the track stretched over the full width.
- Frame RMS was computed after the Hann window (~4 dB low, incomparable with
  global RMS). Now computed on the raw frame.
- Tempo held the whole 5 ms spectrogram in memory (2.26 GB peak on a 6-min
  track). Now block-wise: 346 MB. Onset flux is log-compressed; the period is
  picked with a 120 BPM log-normal prior, raw peaks stay in `tempo_candidates`.
- WAV downsampling had no anti-alias filter; high content folded into the
  spectrum. Now a windowed-sinc low-pass precedes it.
- Key confidence started at 0.5 even on a near-tie. Now it is the margin to
  the runner-up (r1 − r2) / 0.15.
- Bass chroma used 5.4 Hz bins where semitones are ~3 Hz apart; now 16384-pt.
- `Claim.confidence` is required (no silent 1.0 default).
- Documents carry `source.name`, not the analyst's absolute path.
- CLI reports decode errors as one line with exit code 1.

Changed
- Schema `music-bridge/0.2`. JSON omits `signal` unless `--full`.

## 0.1.0 — 2026-12-02

First version by Ada: decode (wave / ffmpeg), measured frames and chroma,
inferred tempo and key, JSON + SVG views, claim provenance, `validate`.
