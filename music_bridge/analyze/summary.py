"""Readable views of the measured layers.

timeline  — the signal layer aggregated into a few dozen rows (measured:
            every value is a mean/median of measured frames over a window).
sections  — boundaries where loudness, timbre and harmony change together
            (inferred: Foote checkerboard novelty over a self-similarity
            matrix). These are change points, not "verse" / "chorus" labels.
developments — spans of sustained directional motion in loudness (inferred:
            the contour simplified to straight runs). A long build has no
            boundary inside it, so change points cannot report it; a
            development says "this span travels", not "something happens here".

These views exist so an agent can read the shape of a whole song in a
few kilobytes instead of a megabyte of frames.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from ..model import Claim
from .chroma import PITCH_NAMES

NICE_STEPS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0)
MAX_ROWS = 48
SILENT_DBFS = -50.0  # below this a window is treated as having no content


def choose_step(duration_s: float, max_rows: int = MAX_ROWS) -> float:
    for step in NICE_STEPS:
        if duration_s / step <= max_rows:
            return step
    return float(math.ceil(duration_s / max_rows))


def _db(power: float) -> float:
    return round(10.0 * math.log10(power + 1e-12), 1)


def _top_pitches(vec: np.ndarray, n: int = 3) -> List[str]:
    if vec.sum() <= 1e-12:
        return []
    order = np.argsort(vec)[::-1][:n]
    return [PITCH_NAMES[i] for i in order if vec[i] > 0.0]


def timeline(frames: Dict, chroma: Dict, duration_s: float, step: float) -> Dict:
    """Aggregate per-frame features into rows of `step` seconds."""
    hop = frames["hop_s"]
    rms = np.asarray(frames["rms"])
    centroid = np.asarray(frames["centroid_hz"])
    low = np.asarray(frames["band_low"])
    mid = np.asarray(frames["band_mid"])
    high = np.asarray(frames["band_high"])
    onset = np.asarray(frames["onset"])
    ch = np.asarray(chroma["chroma"])
    ch_hop = chroma["hop_s"]

    onset_ref = float(np.percentile(onset, 95)) if onset.size else 0.0
    n_rows = max(1, int(math.ceil(duration_s / step)))

    cols = {k: [] for k in ("t", "loud_dbfs", "bright_hz", "low", "mid", "high", "activity", "pitches")}
    for r in range(n_rows):
        t0, t1 = r * step, min((r + 1) * step, duration_s)
        a, b = int(t0 / hop), max(int(t0 / hop) + 1, int(math.ceil(t1 / hop)))
        a, b = min(a, len(rms) - 1), min(b, len(rms))
        sl = slice(a, b)
        power = float(np.mean(rms[sl] ** 2))
        voiced = rms[sl] > 1e-4

        cols["t"].append(round(t0, 2))
        cols["loud_dbfs"].append(_db(power))
        cols["bright_hz"].append(int(round(float(np.median(centroid[sl][voiced])))) if voiced.any() else 0)
        cols["low"].append(round(float(np.mean(low[sl])), 2))
        cols["mid"].append(round(float(np.mean(mid[sl])), 2))
        cols["high"].append(round(float(np.mean(high[sl])), 3))
        cols["activity"].append(
            round(float(np.clip(np.mean(onset[sl]) / onset_ref, 0.0, 1.0)), 2) if onset_ref > 0 else 0.0
        )
        ca, cb = int(t0 / ch_hop), max(int(t0 / ch_hop) + 1, int(math.ceil(t1 / ch_hop)))
        cvec = ch[min(ca, len(ch) - 1):min(cb, len(ch))].mean(axis=0) if len(ch) else np.zeros(12)
        cols["pitches"].append(_top_pitches(cvec) if _db(power) >= SILENT_DBFS else [])

    m = f"mean over {step:g} s windows of the measured frame layer"
    return {
        "step_s": step,
        "rows": n_rows,
        "columns": {
            "t": Claim(cols["t"], "measured", "window start, seconds", 1.0),
            "loud_dbfs": Claim(cols["loud_dbfs"], "measured", m + "; 10*log10(mean RMS^2), full scale = 0 dB", 1.0),
            "bright_hz": Claim(cols["bright_hz"], "measured", "median spectral centroid over the window (non-silent frames)", 1.0),
            "low": Claim(cols["low"], "measured", m + "; energy fraction 0-250 Hz", 1.0),
            "mid": Claim(cols["mid"], "measured", m + "; energy fraction 250-2000 Hz", 1.0),
            "high": Claim(cols["high"], "measured", m + "; energy fraction above 2000 Hz", 1.0),
            "activity": Claim(cols["activity"], "measured",
                              m + "; onset strength relative to the track's 95th percentile (0..1)", 1.0),
            "pitches": Claim(cols["pitches"], "measured",
                             f"three strongest pitch classes of the mean chroma over the window; "
                             f"suppressed below {SILENT_DBFS:.0f} dBFS", 1.0),
        },
    }


def _feature_matrix(frames: Dict, chroma: Dict, duration_s: float, res: float) -> np.ndarray:
    """One row per `res` seconds: loudness, brightness, bands, activity, chroma."""
    hop = frames["hop_s"]
    n = max(1, int(duration_s / res))
    rms = np.asarray(frames["rms"])
    cen = np.asarray(frames["centroid_hz"])
    bands = np.stack([frames["band_low"], frames["band_mid"], frames["band_high"]], axis=1)
    onset = np.asarray(frames["onset"])
    ch = np.asarray(chroma["chroma"])
    ch_hop = chroma["hop_s"]

    rows = []
    for i in range(n):
        a = min(int(i * res / hop), len(rms) - 1)
        b = max(a + 1, min(int((i + 1) * res / hop), len(rms)))
        ca = min(int(i * res / ch_hop), max(len(ch) - 1, 0))
        cb = max(ca + 1, min(int((i + 1) * res / ch_hop), len(ch)))
        loud = 10.0 * np.log10(np.mean(rms[a:b] ** 2) + 1e-12)
        bright = np.log2(np.mean(cen[a:b]) + 1.0)
        cvec = ch[ca:cb].mean(axis=0) if len(ch) else np.zeros(12)
        rows.append(np.concatenate([[loud, bright], bands[a:b].mean(axis=0), [np.mean(onset[a:b])], cvec]))

    feats = np.asarray(rows, dtype=np.float64)
    # z-score each group so loudness (dB) does not outweigh fractions;
    # chroma (12 dims) is scaled down to weigh about as much as the rest.
    mu, sd = feats.mean(axis=0), feats.std(axis=0) + 1e-9
    feats = (feats - mu) / sd
    feats[:, 6:] *= math.sqrt(6.0 / 12.0)
    return feats


def sections(frames: Dict, chroma: Dict, duration_s: float, res: float = 1.0) -> Claim:
    """Change points by Foote novelty; returns a Claim with a list of sections."""
    method = ("Foote checkerboard novelty on a cosine self-similarity matrix of "
              "1 s feature vectors (loudness, brightness, bands, activity, chroma); "
              "peaks >= 6 s apart above mean + 0.5 sd. Boundaries mark changes, "
              "not verse/chorus labels.")

    if duration_s < 12.0:
        return Claim([{"start": 0.0, "end": round(duration_s, 2)}], "inferred",
                     "track shorter than 12 s: treated as one section", 0.0)

    X = _feature_matrix(frames, chroma, duration_s, res)
    n = len(X)
    unit = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    S = unit @ unit.T

    half = int(min(8, max(3, n // 8)))
    g = np.exp(-0.5 * ((np.arange(-half, half) + 0.5) / (0.5 * half)) ** 2)
    sign = np.sign(np.arange(-half, half) + 0.5)
    kernel = np.outer(sign * g, sign * g)

    padded = np.pad(S, half, mode="edge")
    novelty = np.array([np.sum(padded[i:i + 2 * half, i:i + 2 * half] * kernel) for i in range(n)])
    novelty = np.maximum(novelty, 0.0)
    if novelty.max() <= 1e-9:
        return Claim([{"start": 0.0, "end": round(duration_s, 2)}], "inferred", method, 0.0)
    novelty /= novelty.max()

    threshold = novelty.mean() + 0.5 * novelty.std()
    min_gap = int(6.0 / res)
    candidates = [i for i in range(1, n - 1)
                  if novelty[i] >= novelty[i - 1] and novelty[i] > novelty[i + 1]
                  and novelty[i] > threshold and i * res > 3.0 and (n - i) * res > 3.0]
    candidates.sort(key=lambda i: novelty[i], reverse=True)
    chosen: List[int] = []
    for i in candidates:
        if all(abs(i - j) >= min_gap for j in chosen):
            chosen.append(i)
    chosen.sort()

    edges = [0.0] + [round(i * res, 1) for i in chosen] + [round(duration_s, 2)]
    strengths = [None] + [round(float(novelty[i]), 2) for i in chosen]
    out = [{"start": edges[k], "end": edges[k + 1], "boundary_strength": strengths[k]}
           for k in range(len(edges) - 1)]

    conf = round(float(np.mean([s for s in strengths if s is not None])), 2) if chosen else 0.0
    return Claim(out, "inferred", method + "; confidence = mean boundary strength", min(conf, 0.95))



def _trajectory(frames: Dict, chroma: Dict, start_s: float, end_s: float):
    """How a span travels from its first third to its last third.

    Each component keeps its own physical unit; there is deliberately no
    single verdict:
      db       loudness travel, dB (mean power of each third)
      octaves  brightness travel, octaves of the spectral centroid
      activity onset-strength travel, same 0..1 scale as section activity
      harmony  1 - cos(mean chroma) between the thirds; 0 = same pitch content,
               null when either third is effectively silent (per-frame chroma
               is normalised, so silence has no pitch content to compare)
    """
    hop = frames["hop_s"]
    rms = np.asarray(frames["rms"])
    cen = np.asarray(frames["centroid_hz"])
    onset = np.asarray(frames["onset"])
    ch = np.asarray(chroma["chroma"])
    ch_hop = chroma["hop_s"]

    a = min(int(start_s / hop), len(rms) - 1)
    b = max(a + 1, min(int(end_s / hop), len(rms)))
    if b - a < 6:
        return None
    k = max(1, (b - a) // 3)
    left, right = rms[a:a + k], rms[b - k:b]
    # Same normalisation as section activity: onset strength relative to its
    # own p95, so a delta of 0.2 means a fifth of the loudest onset rate.
    ref = float(np.percentile(onset, 95)) if onset.size else 0.0

    def loud(x):
        return 10.0 * np.log10(np.mean(x ** 2) + 1e-12)

    out = {
        "db": round(float(loud(right) - loud(left)), 1),
        "octaves": round(float(np.log2(np.mean(cen[b - k:b]) + 1.0)
                               - np.log2(np.mean(cen[a:a + k]) + 1.0)), 2),
        "activity": (round(float((np.mean(onset[b - k:b])
                                  - np.mean(onset[a:a + k])) / ref), 3)
                     if ref > 0 else 0.0),
        "harmony": None,
    }

    ca = min(int(start_s / ch_hop), max(len(ch) - 1, 0))
    cb = max(ca + 1, min(int(end_s / ch_hop), len(ch)))
    if len(ch) and cb - ca >= 6 and min(loud(left), loud(right)) > SILENT_DBFS:
        ck = max(1, (cb - ca) // 3)
        vl = ch[ca:ca + ck].mean(axis=0)
        vr = ch[cb - ck:cb].mean(axis=0)
        nl, nr = float(np.linalg.norm(vl)), float(np.linalg.norm(vr))
        if nl > 1e-9 and nr > 1e-9:
            out["harmony"] = round(float(1.0 - (vl @ vr) / (nl * nr)), 3)
    return out


def describe_sections(sec_claim: Claim, frames: Dict, chroma: Dict) -> Claim:
    """Measured profile of each inferred section."""
    hop = frames["hop_s"]
    rms = np.asarray(frames["rms"])
    cen = np.asarray(frames["centroid_hz"])
    onset = np.asarray(frames["onset"])
    ch = np.asarray(chroma["chroma"])
    ch_hop = chroma["hop_s"]
    ref = float(np.percentile(onset, 95)) if onset.size else 0.0

    rows = []
    prev_db = None
    for s in sec_claim.value:
        a = min(int(s["start"] / hop), len(rms) - 1)
        b = max(a + 1, min(int(s["end"] / hop), len(rms)))
        ca = min(int(s["start"] / ch_hop), max(len(ch) - 1, 0))
        cb = max(ca + 1, min(int(s["end"] / ch_hop), len(ch)))
        db = _db(float(np.mean(rms[a:b] ** 2)))
        voiced = rms[a:b] > 1e-4
        activity = (round(float(np.clip(np.mean(onset[a:b]) / ref, 0, 1)), 2)
                    if ref > 0 else 0.0)
        # Per-frame chroma is normalised, so a silent span still yields a
        # confident-looking pitch set. Say nothing rather than say nonsense.
        silent = db < SILENT_DBFS
        rows.append({
            "start": s["start"],
            "end": s["end"],
            "loud_dbfs": db,
            "delta_db": None if prev_db is None else round(db - prev_db, 1),
            "bright_hz": (int(round(float(np.median(cen[a:b][voiced]))))
                          if voiced.any() else 0),
            "activity": activity,
            "pitches": ([] if (silent or not len(ch))
                        else _top_pitches(ch[ca:cb].mean(axis=0))),
            "silent": silent,
            "trajectory": _trajectory(frames, chroma, s["start"], s["end"]),
        })
        prev_db = db

    return Claim(rows, "measured",
                 "per-section aggregates of the measured frame layer; pitches "
                 f"are suppressed below {SILENT_DBFS:.0f} dBFS, where normalised "
                 "chroma would report pitch without content; trajectory compares "
                 "the first and last third of each span in physical units "
                 "(section bounds themselves are inferred, see "
                 "structure.sections)", 1.0)


DEVELOPMENT_MIN_SPAN = 20.0      # seconds; shorter motions are not "sustained"
DEVELOPMENT_MIN_DB = 6.0         # net travel below which a span is wobble
DEVELOPMENT_SMOOTH_S = 15.0      # moving average over per-second loudness; motions shorter than this are not "sustained"
DEVELOPMENT_FLOOR_DBFS = -80.0   # digital silence has no loudness to travel
DEVELOPMENT_WINDOW_S = 10.0      # seconds compared at each end of a candidate
DEVELOPMENT_HOLD_DB = 1.0        # the end level must stay clear of the start level
DEVELOPMENT_STEP_S = 5.0         # candidate grid, seconds
DEVELOPMENT_SHIFT_S = 10.0       # a build must survive moving both edges by this
DEVELOPMENT_DRAWDOWN_DB = 6.0    # a retreat inside the span may not undo the travel; bigger = two waves
DEVELOPMENT_MAX_SPAN_S = 600.0   # no single development is longer than this


def _per_second_db(frames: Dict, duration_s: float) -> np.ndarray:
    """One loudness value per second, floored where the file is silent."""
    hop = frames["hop_s"]
    rms = np.asarray(frames["rms"])
    n = max(1, int(round(duration_s)))
    out = np.empty(n)
    for i in range(n):
        a = min(int(i / hop), len(rms) - 1)
        b = max(a + 1, min(int((i + 1) / hop), len(rms)))
        out[i] = 10.0 * math.log10(float(np.mean(rms[a:b] ** 2)) + 1e-12)
    return np.maximum(out, DEVELOPMENT_FLOOR_DBFS)


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    width = max(1, min(width, len(x)))
    if width == 1:
        return x
    kernel = np.ones(width) / width
    left, right = width // 2, width - 1 - width // 2
    padded = np.pad(x, (left, right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _window_means(y: np.ndarray, w: int) -> np.ndarray:
    """means[i] = mean of y[i:i+w]."""
    c = np.concatenate([[0.0], np.cumsum(y)])
    return (c[w:] - c[:-w]) / w


def _window_extreme(y: np.ndarray, w: int, fn) -> np.ndarray:
    out = np.empty(len(y) - w + 1)
    for i in range(len(out)):
        out[i] = fn(y[i:i + w])
    return out


def _linear_fit(y: np.ndarray):
    """Slope (per second) and r² of one least-squares line over the whole span."""
    x = np.arange(len(y), dtype=np.float64)
    a = np.stack([x, np.ones_like(x)], axis=1)
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    pred = a @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 if ss_tot <= 1e-9 else 1.0 - ss_res / ss_tot
    return float(coef[0]), max(0.0, min(1.0, r2))

def developments(frames: Dict, chroma: Dict, duration_s: float) -> Claim:
    """Sustained directional motion — what change points cannot say.

    A long build has no boundary inside it: every short window looks like
    its neighbours, so Foote novelty stays flat and `sections` returns one
    block. Here every candidate span is compared at its two ends: the level
    it ends on must be >= 6 dB away from the level it started on, the last
    seconds must stay clear of the first seconds' extreme (a rise that
    returns is not a build), and the claim must survive shifting both
    boundaries by +-10 s (a claim that depends on where you cut it is a
    phase of the wobble, not a build). Boundaries are then tightened to the
    span's lowest point in its first half and highest in its second.
    """
    method = (
        f"per-second loudness (dB, floored at {DEVELOPMENT_FLOOR_DBFS:.0f}), "
        f"{DEVELOPMENT_SMOOTH_S:.0f} s moving average; candidate spans >= "
        f"{DEVELOPMENT_MIN_SPAN:.0f} s compared at their ends: mean of the last "
        f"{DEVELOPMENT_WINDOW_S:.0f} s vs mean of the first "
        f"{DEVELOPMENT_WINDOW_S:.0f} s (net travel >= {DEVELOPMENT_MIN_DB:.0f} dB); "
        f"the end must stay >= {DEVELOPMENT_HOLD_DB:.0f} dB clear of the start's "
        f"extreme and no retreat inside the span may exceed "
        f"{DEVELOPMENT_DRAWDOWN_DB:.0f} dB; travel must survive shifting both "
        f"boundaries by +-{DEVELOPMENT_SHIFT_S:.0f} s; overlapping candidates merge "
        "to the strongest travel, ties to the tighter span; boundaries tightened to "
        "the end of the starting plateau and the start of the finishing plateau; "
        "rate_db_min and r² come from one least-squares line over the whole span. "
        "A development is a span that travels, not a boundary — see "
        "structure.sections for change points.")

    if duration_s < DEVELOPMENT_MIN_SPAN + DEVELOPMENT_WINDOW_S:
        return Claim([], "inferred", method, 0.0)

    loud = _per_second_db(frames, duration_s)
    y = _moving_average(loud, int(round(DEVELOPMENT_SMOOTH_S)))
    n = len(y)
    w = max(1, int(round(DEVELOPMENT_WINDOW_S)))
    if n < DEVELOPMENT_MIN_SPAN + w:
        return Claim([], "inferred", method, 0.0)

    means = _window_means(y, w)
    wmax = _window_extreme(y, w, np.max)
    wmin = _window_extreme(y, w, np.min)

    def delta(s: int, e: int) -> float:
        """Level at the end of [s, e) minus level at its start."""
        return float(means[e - w] - means[s])

    def qualifies(s: int, e: int) -> bool:
        d = delta(s, e)
        if abs(d) < DEVELOPMENT_MIN_DB:
            return False
        if e - s < w:
            return False
        seg = y[s:e]
        if d > 0:
            if wmin[e - w] < wmax[s] + DEVELOPMENT_HOLD_DB:
                return False
            # a rise interrupted by a deeper retreat is two waves, not one build
            if float(np.max(np.maximum.accumulate(seg) - seg)) > DEVELOPMENT_DRAWDOWN_DB:
                return False
        else:
            if wmax[e - w] > wmin[s] - DEVELOPMENT_HOLD_DB:
                return False
            if float(np.max(seg - np.minimum.accumulate(seg))) > DEVELOPMENT_DRAWDOWN_DB:
                return False
        return True

    span_min = int(round(DEVELOPMENT_MIN_SPAN))
    span_max = min(int(round(DEVELOPMENT_MAX_SPAN_S)), n)
    step = max(1, int(round(DEVELOPMENT_STEP_S)))
    shift = max(1, int(round(DEVELOPMENT_SHIFT_S)))

    cands = []
    for length in range(span_min, span_max + 1, step):
        starts = np.arange(shift, n - length - shift + 1, step)
        if starts.size == 0:
            continue
        for s in starts:
            s, e = int(s), int(s) + length
            if not qualifies(s, e):
                continue
            # a build must not depend on where the span is cut
            if not all(qualifies(s + ds, e + de)
                       for ds in (-shift, shift) for de in (-shift, shift)):
                continue
            cands.append((abs(delta(s, e)), length, s))

    if not cands:
        return Claim([], "inferred", method, 0.0)

    cands.sort(key=lambda c: (-c[0], c[1]))
    chosen = []
    for _, length, s in cands:
        e = s + length
        if any(not (e <= cs or s >= ce) for cs, ce in chosen):
            continue
        chosen.append((s, e))
    chosen.sort()

    rows = []
    for s, e in chosen:
        # tighten: start where the starting plateau ends, end where the
        # finishing plateau begins (0.5 dB of the extreme counts as plateau)
        mid = s + (e - s) // 2
        head, tail = y[s:mid], y[mid:e]
        low = np.flatnonzero(head <= head.min() + 0.5)
        high = np.flatnonzero(tail >= tail.max() - 0.5)
        a = s + int(low[-1]) if low.size else s
        b = mid + int(high[0]) if high.size else e
        if b - a >= span_min and qualifies(a, b):
            s, e = a, b
        d = delta(s, e)
        slope, r2 = _linear_fit(y[s:e + 1])
        rows.append({
            "start": float(s),
            "end": float(e),
            "direction": "rise" if d > 0 else "fall",
            "delta_db": round(d, 1),
            "rate_db_min": round(slope * 60.0, 2),
            "r2": round(r2, 2),
            "trajectory": _trajectory(frames, chroma, float(s), float(e)),
        })

    conf = (round(float(np.mean([r["r2"] for r in rows])), 2) if rows else 0.0)
    return Claim(rows, "inferred", method, min(conf, 0.95))
