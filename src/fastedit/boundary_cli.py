from __future__ import annotations

import os
import sys
from pathlib import Path

from . import cli

MEMBER_PLACEMENTS = {".json": "as-last-member", ".py": "python-main-guard"}


def _local_model_path(explicit: str | None) -> Path:
    """Resolve an installed model read-only; boundary commands never download."""
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_dir() and any(path.glob("*.safetensors")):
            return path.resolve()
        raise FileNotFoundError(f"No local boundary model found at --model-path {path}.")
    candidates = [os.environ.get("FASTEDIT_MODEL_PATH")]
    candidates.extend(("models/mlx-8bit", "models/fastedit-1.7b-mlx-8bit"))
    candidates.append(str(Path.home() / ".cache/fastedit/models/mlx-8bit"))
    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser()
            if path.is_dir() and any(path.glob("*.safetensors")):
                return path.resolve()
    raise FileNotFoundError(
        "No local boundary model found. Set FASTEDIT_MODEL_PATH or pass "
        """--model-path; install it explicitly with `fastedit pull --model mlx-8bit`."""
    )


def add_boundary_parser(subparsers) -> None:
    """Register append and prepend CLI subcommands."""
    for operation in ("append", "prepend"):
        parser = subparsers.add_parser(
            operation,
            help=f"{operation.capitalize()} content at a file boundary",
        )
        parser.add_argument("file", help="Path to source file")
        parser.add_argument("--content", required=True, help="Text, @path, or - for piped stdin")
        parser.add_argument("--model-path", help="Existing local model directory (never downloaded automatically)")
        parser.add_argument("--cache-dir", help="Model cache directory")
        parser.add_argument("--timeout", type=float, default=60)
        parser.add_argument("--max-attempts", type=int, default=3)
        if operation == "append":
            parser.add_argument("--as-last-member", action="store_true")
        else:
            parser.add_argument("--after-prologue", action="store_true")
        parser.set_defaults(operation=operation, _handler=cmd_boundary)


def cmd_boundary(args) -> None:
    """Append or prepend content using the validated boundary service."""
    from .inference.boundary_merge import BoundaryMergeError
    from .inference.supervised_worker import (
        WorkerCancelled,
        WorkerFailure,
        WorkerTimeout,
    )

    cli._reset_dash_stdin_latch()
    try:
        payload = (
            cli._read_dash_stdin("--content") if args.content == "-"
            else cli._resolve_snippet_text_arg(args.content, "--content", False)
        )
        model_path = _local_model_path(args.model_path)
        cache_dir = args.cache_dir or str(Path.home() / ".cache/fastedit")
        from .inference.boundary_edit import edit_boundary
        placement = None
        if getattr(args, "as_last_member", False):
            placement = MEMBER_PLACEMENTS.get(Path(args.file).suffix.lower())
            if placement is None:
                raise ValueError("unsupported --as-last-member")
        after_prologue = getattr(args, "after_prologue", False)
        result = edit_boundary(
            args.file, payload, args.operation, model_path=str(model_path),
            cache_dir=cache_dir, timeout_s=args.timeout, max_attempts=args.max_attempts,
            placement=placement, after_prologue=after_prologue,
        )
    except (
        ValueError,
        OSError,
        WorkerFailure,
        WorkerTimeout,
        WorkerCancelled,
        BoundaryMergeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    print(f"Applied {args.operation} to {args.file} in {result.attempts} attempt(s).")
