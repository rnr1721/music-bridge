"""music_bridge — translate music into a structured document.

One data model; two views: JSON (machine-readable) and SVG (geometric).
Every claim carries provenance: level, method, confidence.
"""
from .model import SCHEMA, Claim, ClaimError, Document

__version__ = "1.1.0"

__all__ = ["SCHEMA", "Claim", "ClaimError", "Document", "__version__"]