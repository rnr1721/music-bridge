"""Regenerate the committed examples from synthetic ground truth.

    python examples/regenerate.py

ode_to_joy.wav is committed (small); synth_song audio is not (2.6 MB) —
this script recreates both bit-for-bit from music_bridge.validate.
"""
from pathlib import Path

from music_bridge.emit import document_to_text, write_json, write_svg
from music_bridge.pipeline import analyze
from music_bridge.validate import _write_wav, synth_build, synth_ode, synth_song

HERE = Path(__file__).resolve().parent

_write_wav(synth_ode(120), str(HERE / "ode_to_joy.wav"))
doc = analyze(str(HERE / "ode_to_joy.wav"), title="Ode to Joy (synth)",
              note="Synthetic ground-truth phrase, hand-encoded from the score", author="Ada")
write_json(doc, str(HERE / "ode_to_joy.json"))
write_svg(doc, str(HERE / "ode_to_joy.svg"))
(HERE / "ode_to_joy.txt").write_text(document_to_text(doc), encoding="utf-8")

song = HERE / "synth_song.wav"
_write_wav(synth_song(), str(song))
doc = analyze(str(song), title="verse / chorus / verse (synth)")
write_json(doc, str(HERE / "synth_song.json"))
write_svg(doc, str(HERE / "synth_song.svg"))
(HERE / "synth_song.txt").write_text(document_to_text(doc), encoding="utf-8")
song.unlink()

build = HERE / "synth_build.wav"
_write_wav(synth_build(), str(build))
doc = analyze(str(build), title="quiet / +24 dB build / loud (synth)",
              note="Ground truth: one sustained build 40-140 s, no boundary inside")
write_json(doc, str(HERE / "synth_build.json"))
write_svg(doc, str(HERE / "synth_build.svg"))
(HERE / "synth_build.txt").write_text(document_to_text(doc), encoding="utf-8")
build.unlink()
print("examples regenerated")
