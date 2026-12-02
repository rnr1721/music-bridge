# Changelog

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
