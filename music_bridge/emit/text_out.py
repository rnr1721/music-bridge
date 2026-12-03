"""Render a Document as compact plain text — the view an agent reads.

Same numbers as the JSON summary, laid out for a language model: a header
with the inferred facts and their confidence, the inferred sections with
measured profiles, then the timeline. A four-minute song fits in ~4 KB.
Every inferred value is marked as such; nothing here is new information.
"""
from __future__ import annotations

from typing import List, Optional

from ..model import Document

BAR_WIDTH = 10
MIN_SPAN_DB = 12.0


def _mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


def _bar(value: float, lo: float, hi: float, width: int = BAR_WIDTH) -> str:
    if hi - lo < 1e-9:
        filled = width if value > -120 else 0
    else:
        filled = int(round((value - lo) / (hi - lo) * width))
    filled = max(0, min(width, filled))
    return "#" * filled + "." * (width - filled)


def _khz(hz: float) -> str:
    return f"{hz / 1000:.1f}k" if hz >= 1000 else f"{int(hz)}"


def document_to_text(doc: Document) -> str:
    w, st, sm = doc.work, doc.structure, doc.summary
    lines: List[str] = []

    gen = doc.generator or {}
    src = w.get("source", {})
    dur = w["duration_s"].value
    lines.append(f"music-bridge {gen.get('version', '?')} · {src.get('name', '?')} · "
                 f"{_mmss(dur)} · sha256 {str(src.get('sha256', ''))[:12]}")

    ident = [f"{k}: {w[k].value}" for k in ("title", "artist", "album", "year") if w.get(k) is not None]
    if ident:
        lines.append("  ".join(ident) + "   (caller-provided, unverified)")

    tempo, cands = st["tempo_bpm"], st["tempo_candidates"]
    alt = ", ".join(str(c["bpm"]) for c in cands.value if abs(c["bpm"] - tempo.value) / max(tempo.value, 1e-9) > 0.04)
    lines.append(f"tempo  ~{tempo.value} BPM   inferred, confidence {tempo.confidence}"
                 + (f"; other periodicities: {alt}" if alt else ""))

    key, kc = st["key"], st.get("key_candidates")
    lines.append(f"key    {key.value}   inferred, confidence {key.confidence}")
    if kc is not None and len(kc.value) >= 2:
        top, second = kc.value[0], kc.value[1]
        # confidence 0.35 = margin 0.053: below it the top two readings
        # are not separable in practice, so name them as a pair.
        verdict = "  — undecided, read as a pair" if key.confidence < 0.35 else ""
        lines.append(f"       pair: {top['key']} r={top['r']} vs {second['key']} "
                     f"r={second['r']} (margin {top['r'] - second['r']:.3f}){verdict}")
        rest = ", ".join(f"{c['key']} r={c['r']}" for c in kc.value[2:])
        if rest:
            lines.append(f"       then: {rest}")

    g = sm.get("global") or {}
    if g:
        lines.append(f"level  {g['rms_dbfs'].value} dBFS average, dynamic range "
                     f"{g['dynamic_range_db'].value} dB   measured")

    sec = sm.get("sections")
    if sec is not None and sec.value:
        lines.append("")
        lines.append(f"sections — inferred change points (confidence {st['sections'].confidence}), "
                     "NOT verse/chorus labels; profiles measured:")
        lines.append("  #  span          loud     change  bright  activity  pitches")
        for i, s in enumerate(sec.value, 1):
            delta = "   —  " if s["delta_db"] is None else f"{s['delta_db']:+5.1f}dB"
            lines.append(
                f"  {i:<2} {_mmss(s['start']):>5}–{_mmss(s['end']):<5}  "
                f"{s['loud_dbfs']:6.1f}dB  {delta}  {_khz(s['bright_hz']):>5}   "
                f"{s['activity']:.2f}     {' '.join(s['pitches'])}"
            )

    dev = st.get("developments")
    if dev is not None and dev.value:
        lines.append("")
        lines.append("developments — inferred sustained motion, NOT boundaries "
                     "(r² = how steadily the span travels):")
        for d in dev.value:
            lines.append(f"  {_mmss(d['start']):>5}–{_mmss(d['end']):<5}  "
                         f"{d['direction']} {d['delta_db']:+5.1f} dB  "
                         f"({d['rate_db_min']:+.1f} dB/min, r² {d['r2']:.2f})")

    tl = sm.get("timeline")
    if tl is not None:
        c = tl["columns"]
        loud = c["loud_dbfs"].value
        audible = [v for v in loud if v > -80]
        lo, hi = (min(audible), max(audible)) if audible else (-80.0, 0.0)
        # at least a 12 dB scale: a 0.1 dB wobble must not swing the bar empty-to-full
        lo = min(lo, hi - MIN_SPAN_DB)
        lines.append("")
        lines.append(f"timeline — {tl['step_s']:g} s per row, measured; bar = loudness relative "
                     f"to this track ({lo:.0f}..{hi:.0f} dBFS)")
        lines.append("   time  loudness            bright  low/mid/high    act  pitches")
        for i in range(tl["rows"]):
            lines.append(
                f"  {_mmss(c['t'].value[i]):>5}  {_bar(loud[i], lo, hi)} {loud[i]:6.1f}  "
                f"{_khz(c['bright_hz'].value[i]):>5}  "
                f"{c['low'].value[i]:.2f}/{c['mid'].value[i]:.2f}/{c['high'].value[i]:.2f}  "
                f"{c['activity'].value[i]:.2f}  {' '.join(c['pitches'].value[i])}"
            )

    unknowns: Optional[list] = (doc.interpretation or {}).get("unknowns")
    if unknowns:
        lines.append("")
        lines.append("not captured: " + "; ".join(u.split(":")[0] for u in unknowns))

    note = (doc.interpretation or {}).get("text")
    if note:
        by = (doc.interpretation or {}).get("author") or "unknown"
        lines.append(f"note by {by} (interpretation, not measured): {note}")

    return "\n".join(lines) + "\n"
