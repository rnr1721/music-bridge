"""Serialize a Document to JSON — the machine view.

The layout is structural: one key per line, but long numeric columns stay
on a single line, so a three-minute song remains a document an agent can
read instead of a wall of one-number-per-line.
"""
from __future__ import annotations

import json
from typing import Any

from ..model import Document


def _encode(obj: Any, level: int = 0) -> str:
    pad = "  " * level
    pad_in = "  " * (level + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [
            f'{pad_in}{json.dumps(k, ensure_ascii=False)}: {_encode(v, level + 1)}'
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, (list, tuple)):
        if not obj:
            return "[]"
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return json.dumps(obj, separators=(",", ":"))
        items = [f"{pad_in}{_encode(v, level + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False)


def document_to_json(doc: Document, full: bool = False) -> str:
    """full=False omits the per-frame signal layer (summary is enough to read)."""
    return _encode(doc.to_dict(full=full)) + "\n"


def write_json(doc: Document, path: str, full: bool = False) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(document_to_json(doc, full=full))