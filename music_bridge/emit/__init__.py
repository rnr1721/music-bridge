"""Emitters: two views of one data model."""
from .json_out import document_to_json, write_json
from .svg_out import document_to_svg, write_svg

__all__ = ["document_to_json", "write_json", "document_to_svg", "write_svg"]
