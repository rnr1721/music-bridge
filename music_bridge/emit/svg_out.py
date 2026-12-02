"""Render a Document as an SVG piano-roll — the geometric view.

The same numbers as the JSON, drawn: x = time, y = pitch class,
opacity = chroma energy, plus the RMS envelope as a line. Nothing here
adds information that is not in the document; the SVG is a projection,
not a second opinion.
"""
from __future__ import annotations

from typing import List
from xml.sax.saxutils import escape

from ..analyze.chroma import PITCH_NAMES
from ..model import Document

BG = "#111418"
GRID = "#1c222b"
ROW_ALT = "#161c24"
CELL = "#4fc3f7"
RMS = "#ffb74d"
TEXT = "#d7dde5"
MUTED = "#8a94a3"


def _fmt_claim(claim) -> str:
    if claim is None:
        return "unknown"
    return f"{claim.value} ({claim.level}, confidence {claim.confidence})"


def document_to_svg(doc: Document, width: int = 1400, row_h: int = 30,
                    max_cols: int = 600) -> str:
    chroma_cols = doc.signal["chroma"]["columns"]
    t = chroma_cols["t"].value
    n = len(t)
    if n == 0:
        raise ValueError("empty chroma layer; nothing to draw")

    step = max(1, n // max_cols)
    starts = list(range(0, n, step))
    chroma_hop = doc.signal["chroma"]["hop_s"]

    def pool(column: List[float], hop: float) -> List[float]:
        """Max over the same TIME window for every column, whatever its hop.

        0.1 pooled by index: RMS (100 ms hop) was cut with chroma (250 ms)
        indices, so the line showed only the first 40% of the track.
        """
        out = []
        for s in starts:
            t0, t1 = s * chroma_hop, (s + step) * chroma_hop
            a = int(round(t0 / hop))
            b = max(a + 1, int(round(t1 / hop)))
            window = column[a:b]
            out.append(max(window) if window else 0.0)
        return out

    chroma_pooled = {name: pool(chroma_cols[name].value, chroma_hop) for name in PITCH_NAMES}
    rms_pooled = pool(doc.signal["columns"]["rms"].value, doc.signal["hop_s"])
    max_rms = max(rms_pooled) or 1.0

    margin = 40
    header_h = 86
    grid_w = width - 2 * margin
    n_cols = len(starts)
    cell_w = grid_w / n_cols
    grid_h = 12 * row_h
    rms_h = 46
    height = header_h + grid_h + rms_h + 56

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="{BG}"/>',
    ]

    title = doc.work.get("title")
    title_text = title.value if title is not None and title.value else "(untitled)"
    tempo = doc.structure.get("tempo_bpm")
    key = doc.structure.get("key")
    duration = doc.work.get("duration_s")

    parts.append(
        f'<text x="{margin}" y="34" fill="{TEXT}" font-family="monospace" '
        f'font-size="18">{escape(str(title_text))}</text>'
    )
    sub = (f"duration {_fmt_claim(duration)}  |  tempo {_fmt_claim(tempo)}"
           f"  |  key {_fmt_claim(key)}")
    parts.append(
        f'<text x="{margin}" y="58" fill="{MUTED}" font-family="monospace" '
        f'font-size="12">{escape(sub)}</text>'
    )
    parts.append(
        f'<text x="{margin}" y="76" fill="{MUTED}" font-family="monospace" '
        f'font-size="10">chroma = measured, L1 per frame; key, tempo, section lines = inferred; '
        f'methods and confidence live in the JSON</text>'
    )

    for r in range(12):
        y = header_h + r * row_h
        fill = ROW_ALT if r % 2 == 0 else GRID
        parts.append(
            f'<rect x="{margin}" y="{y}" width="{grid_w}" height="{row_h}" fill="{fill}"/>'
        )

    # cells: B at the top, C at the bottom
    for r, name in enumerate(reversed(PITCH_NAMES)):
        y = header_h + r * row_h
        for i, v in enumerate(chroma_pooled[name]):
            if v <= 0.02:
                continue
            x = margin + i * cell_w
            opacity = min(1.0, 0.08 + 0.92 * v)
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{cell_w + 0.4:.2f}" '
                f'height="{row_h}" fill="{CELL}" opacity="{opacity:.2f}"/>'
            )

    for r, name in enumerate(reversed(PITCH_NAMES)):
        y = header_h + r * row_h + row_h * 0.7
        parts.append(
            f'<text x="{margin - 8}" y="{y:.0f}" fill="{MUTED}" text-anchor="end" '
            f'font-family="monospace" font-size="11">{name}</text>'
        )

    y0 = header_h + grid_h + 18
    parts.append(
        f'<text x="{margin - 8}" y="{y0 + rms_h * 0.7:.0f}" fill="{MUTED}" '
        f'text-anchor="end" font-family="monospace" font-size="11">rms</text>'
    )
    points = []
    for i, v in enumerate(rms_pooled):
        x = margin + i * cell_w + cell_w / 2
        y = y0 + rms_h - (v / max_rms) * rms_h
        points.append(f"{x:.2f},{y:.2f}")
    joined = " ".join(points)
    parts.append(
        f'<polyline points="{joined}" fill="none" stroke="{RMS}" stroke-width="1.2"/>'
    )

    sec = doc.structure.get("sections")
    total_t = n * chroma_hop
    if sec is not None and total_t > 0:
        for item in sec.value[1:]:
            x = margin + (item["start"] / total_t) * grid_w
            parts.append(
                f'<line x1="{x:.2f}" y1="{header_h}" x2="{x:.2f}" y2="{y0 + rms_h}" '
                f'stroke="{TEXT}" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
            )

    parts.append(
        f'<text x="{margin}" y="{height - 16}" fill="{MUTED}" font-family="monospace" '
        f'font-size="10">music-bridge — geometric view of the same data model as the JSON</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def write_svg(doc: Document, path: str, **kwargs) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(document_to_svg(doc, **kwargs))
