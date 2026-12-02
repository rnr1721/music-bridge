"""music_bridge.model — one data model, two views (JSON, SVG).

Design rule: every factual claim about the music carries provenance:
    level      — measured, inferred or guessed
    method     — how it was obtained (re-runnable description)
    confidence — 0..1, honest, not decorative

An unmarked claim is a defect, not a convenience.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SCHEMA = "music-bridge/0.2"
LEVELS = ("measured", "inferred", "guessed")


class ClaimError(ValueError):
    """Raised when a claim is emitted without honest provenance."""


@dataclass(frozen=True)
class Claim:
    """A single statement about the music, with its epistemic status."""

    value: Any
    level: str
    method: str
    confidence: float  # required: an unstated confidence is a decorative one

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ClaimError(f"level must be one of {LEVELS}, got {self.level!r}")
        if not self.method or not str(self.method).strip():
            raise ClaimError("a claim without a method is a defect")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ClaimError(f"confidence must be in [0, 1], got {self.confidence!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "level": self.level,
            "method": self.method,
            "confidence": round(float(self.confidence), 3),
        }


def _encode(obj: Any) -> Any:
    """Recursively serialize Claims inside plain dicts/lists."""
    if isinstance(obj, Claim):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {key: _encode(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(item) for item in obj]
    return obj


@dataclass
class Document:
    """The whole music-bridge document.

    Layers:
      work           — what this recording is (identity, source, duration)
      summary        — coarse timeline an agent can actually read (measured,
                       aggregated from the signal layer)
      signal         — measured per-frame numbers (re-runnable); large, so
                       it is only emitted on request (full=True)
      structure      — musical structure inferred from the signal
      interpretation — free text, quarantined from the facts above
    """

    work: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    signal: Dict[str, Any] = field(default_factory=dict)
    structure: Dict[str, Any] = field(default_factory=dict)
    interpretation: Dict[str, Any] = field(default_factory=dict)
    generator: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, full: bool = False) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA,
            "generator": _encode(self.generator),
            "work": _encode(self.work),
            "summary": _encode(self.summary),
            "structure": _encode(self.structure),
            "interpretation": _encode(self.interpretation),
        }
        if full:
            out["signal"] = _encode(self.signal)
        return out
