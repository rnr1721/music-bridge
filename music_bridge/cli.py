"""Command-line interface for music-bridge."""
from __future__ import annotations

import argparse
import sys

from .emit import document_to_json, write_json, write_svg
from .pipeline import analyze
from .validate import run_checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="music-bridge",
        description="Translate music into a structured, honest document.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="analyze an audio file into JSON and/or SVG")
    a.add_argument("file")
    a.add_argument("--json", dest="json_path", default=None,
                   help="write JSON here (default: stdout)")
    a.add_argument("--svg", dest="svg_path", default=None, help="write SVG here")
    a.add_argument("--title")
    a.add_argument("--artist")
    a.add_argument("--album")
    a.add_argument("--year", type=int)
    a.add_argument("--note", help="free-text interpretation, quarantined")
    a.add_argument("--author", help="who wrote the note")

    sub.add_parser("validate", help="run synthetic ground-truth checks")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "analyze":
        doc = analyze(
            args.file, title=args.title, artist=args.artist, album=args.album,
            year=args.year, note=args.note, author=args.author,
        )
        if args.json_path:
            write_json(doc, args.json_path)
            print(f"json: {args.json_path}", file=sys.stderr)
        else:
            sys.stdout.write(document_to_json(doc) + "\n")
        if args.svg_path:
            write_svg(doc, args.svg_path)
            print(f"svg: {args.svg_path}", file=sys.stderr)
        return 0

    if args.command == "validate":
        return 0 if run_checks() else 1

    return 2
