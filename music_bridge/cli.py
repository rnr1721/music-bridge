"""Command-line interface for music-bridge."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .decode import DecodeError
from .emit import document_to_json, document_to_text, write_json, write_svg
from .pipeline import analyze
from .validate import run_checks


def _add_meta(p: argparse.ArgumentParser) -> None:
    p.add_argument("file")
    p.add_argument("--title")
    p.add_argument("--artist")
    p.add_argument("--album")
    p.add_argument("--year", type=int)
    p.add_argument("--note", help="free-text interpretation, quarantined")
    p.add_argument("--author", help="who wrote the note")
    p.add_argument("--step", type=float, default=None,
                   help="timeline row length in seconds (default: chosen from duration)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="music-bridge",
        description="Translate music into a structured, honest document.",
    )
    parser.add_argument("--version", action="version", version=f"music-bridge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    listen = sub.add_parser("listen", help="compact text summary for an agent to read")
    _add_meta(listen)

    a = sub.add_parser("analyze", help="analyze an audio file into JSON and/or SVG")
    _add_meta(a)
    a.add_argument("--json", dest="json_path", default=None,
                   help="write JSON here (default: stdout)")
    a.add_argument("--svg", dest="svg_path", default=None, help="write SVG here")
    a.add_argument("--full", action="store_true",
                   help="include the per-frame signal layer (large)")

    sub.add_parser("validate", help="run synthetic ground-truth checks")
    return parser


def _analyze(args):
    return analyze(
        args.file, title=args.title, artist=args.artist, album=args.album,
        year=args.year, note=args.note, author=args.author, step=args.step,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.command == "listen":
            sys.stdout.write(document_to_text(_analyze(args)))
            return 0

        if args.command == "analyze":
            doc = _analyze(args)
            if args.json_path:
                write_json(doc, args.json_path, full=args.full)
                print(f"json: {args.json_path}", file=sys.stderr)
            else:
                sys.stdout.write(document_to_json(doc, full=args.full))
            if args.svg_path:
                write_svg(doc, args.svg_path)
                print(f"svg: {args.svg_path}", file=sys.stderr)
            return 0

        if args.command == "validate":
            return 0 if run_checks() else 1

    except DecodeError as exc:
        print(f"music-bridge: cannot decode: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"music-bridge: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
