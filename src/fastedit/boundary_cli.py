from __future__ import annotations

import sys
from pathlib import Path

from . import cli

MEMBER_PLACEMENTS = {".json": "as-last-member", ".py": "python-main-guard"}


def add_boundary_parser(subparsers) -> None:
    """Register append and prepend CLI subcommands."""
    for operation in ("append", "prepend"):
        parser = subparsers.add_parser(
            operation,
            help=f"{operation.capitalize()} content at a file boundary (no model, 0 tokens)",
        )
        parser.add_argument("file", help="Path to source file")
        parser.add_argument(
            "--content", required=True,
            help="Text to insert, @path to read it from a file, or - for piped stdin",
        )
        if operation == "append":
            parser.add_argument(
                "--as-last-member", action="store_true",
                help="Insert as the last member instead of at the end of the file: before the closing "
                     "brace or bracket of a JSON object or array, or before the Python "
                     "`if __name__ == \"__main__\":` guard",
            )
        else:
            parser.add_argument(
                "--after-prologue", action="store_true",
                help="Insert after the file prologue (shebang, coding line, frontmatter) instead of at "
                     "the first byte",
            )
        parser.set_defaults(operation=operation, _handler=cmd_boundary)


def cmd_boundary(args) -> None:
    """Append or prepend content using the validated boundary service."""
    cli._reset_dash_stdin_latch()
    try:
        payload = (
            cli._read_dash_stdin("--content") if args.content == "-"
            else cli._resolve_snippet_text_arg(args.content, "--content", False)
        )
        from .inference.boundary_edit import edit_boundary
        placement = None
        if getattr(args, "as_last_member", False):
            placement = MEMBER_PLACEMENTS.get(Path(args.file).suffix.lower())
            if placement is None:
                raise ValueError("unsupported --as-last-member")
        after_prologue = getattr(args, "after_prologue", False)
        result = edit_boundary(
            args.file, payload, args.operation, placement=placement, after_prologue=after_prologue,
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    verb = "Appended" if args.operation == "append" else "Prepended"
    print(
        f"{verb} {result.lines} line(s) to {args.file}. "
        "latency: 0ms, 0 tok/s, 0 tokens"
    )
