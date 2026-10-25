from __future__ import annotations

import json
import sys
from pathlib import Path


def add_batch_parser(subparsers) -> None:
    """Register the deterministic, review-first batch job commands."""
    job = subparsers.add_parser("job", help="Plan and manage deterministic batch jobs")
    commands = job.add_subparsers(dest="job_command", required=True)
    plan = commands.add_parser("plan", help="Create a review-only plan (does not edit files)")
    plan.add_argument("manifest")
    plan.add_argument("--out", required=True, dest="job_dir")
    plan.add_argument("--model-path")
    plan.add_argument("--cache-dir")
    plan.add_argument("--model-timeout", type=float, default=60)
    plan.add_argument("--max-model-calls", type=int, default=1000)
    for name, help_text in (
        ("apply", "Apply a verified plan"),
        ("resume", "Resume the same idempotent executor"),
        ("status", "Show journal status as JSON"),
        ("cancel", "Request cancellation"),
        ("rollback", "Restore safely recoverable original files"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("job_dir")


def cmd_job(args) -> None:
    """Dispatch batch job operations to the existing manifest/plan/executor APIs."""
    from .batch_execute import run_batch
    from .batch_manifest import load_manifest
    from .batch_plan import create_plan, read_plan
    from .batch_recovery import cancel_batch, recover_batch, status_batch

    try:
        directory = Path(args.job_dir) if hasattr(args, "job_dir") else None
        if args.job_command == "plan":
            manifest = load_manifest(args.manifest)
            generator = None
            if args.model_path is not None or args.cache_dir is not None:
                if not args.model_path or not args.cache_dir:
                    raise ValueError("--model-path and --cache-dir must be supplied together")
                from .batch_boundary import make_boundary_generator
                generator = make_boundary_generator({"model_path": args.model_path, "cache_dir": args.cache_dir,
                    "timeout_s": args.model_timeout, "max_model_calls": args.max_model_calls})
            plan = create_plan(manifest, args.job_dir, boundary_generator=generator)
            counts = {state: 0 for state in ("planned", "refused")}
            for entry in read_plan(plan, manifest.root):
                if entry.get("status") in counts:
                    counts[entry["status"]] += 1
            print(json.dumps({"plan": str(plan), **counts}, sort_keys=True))
            if counts["refused"]:
                raise SystemExit(1)
            return
        if args.job_command in {"apply", "resume"}:
            root = _job_root(directory)
            counts = run_batch(directory / "plan.jsonl", root, resume=args.job_command == "resume")
        elif args.job_command == "status":
            counts = status_batch(directory)
        elif args.job_command == "cancel":
            cancel_batch(directory)
            counts = {"cancelled": 1}
        else:
            root = _job_root(directory)
            counts = recover_batch(directory, root)
        print(json.dumps(counts, sort_keys=True))
        if any(counts.get(key, 0) for key in ("refused", "failed", "cancelled")):
            raise SystemExit(1)
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _job_root(directory: Path) -> Path:
    """Read and validate the root recorded in a version-one job manifest."""
    metadata = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    root_value = metadata.get("root") if isinstance(metadata, dict) else None
    if metadata.get("version") != 1 or not isinstance(root_value, str):
        raise ValueError("job metadata must contain version 1 and an absolute root")
    root = Path(root_value)
    if not root.is_absolute():
        raise ValueError("job root must be absolute")
    resolved = root.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError("job root must be a directory")
    return resolved
