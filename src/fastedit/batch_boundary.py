from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .file_lock import acquire_edit_lock
from .inference.append_plan import plan_boundary_file
from .inference.boundary_edit import (
    _expected_insert,
    _model_candidate,
    refuse_append_inside_open_fence,
)
from .inference.boundary_merge import merge_boundary
from .mcp.backup import _atomic_write
from .resource_hub import acquire_heavy_slot_for_path


def generate_boundary_bytes(original: bytes, payload: str, operation: str, source_path: str | Path,
                            model_config: dict[str, Any]) -> bytes:
    """Plan and model a boundary insertion without modifying its source."""
    path = Path(source_path)
    with acquire_heavy_slot_for_path(path):
        return _generate_boundary_bytes(original, payload, operation, path, model_config)


def _reserve_model_call(config: dict[str, Any]) -> None:
    budget_file = config.get("budget_file")
    if budget_file is None:
        if config["counter"][0] >= config["max_model_calls"]:
            raise RuntimeError("maximum model calls exhausted")
        config["counter"][0] += 1
        return
    path = Path(budget_file)
    with acquire_edit_lock(path):
        try:
            budget = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(budget, dict) or set(budget) != {"max_attempts", "used"}
                    or type(budget["max_attempts"]) is not int or type(budget["used"]) is not int
                    or budget["max_attempts"] != config["max_model_calls"] or budget["used"] < 0
                    or budget["used"] > budget["max_attempts"]):
                raise ValueError("invalid model budget")
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise RuntimeError("model budget missing or malformed") from exc
        if budget["used"] >= budget["max_attempts"]:
            raise RuntimeError("maximum model calls exhausted")
        budget["used"] += 1
        _atomic_write(path, json.dumps(budget, sort_keys=True) + "\n", backups=None)


def _generate_boundary_bytes(original: bytes, payload: str, operation: str, path: Path,
                             model_config: dict[str, Any]) -> bytes:
    plan = plan_boundary_file(path, payload, operation=operation,
                              placement="eof" if operation == "append" else "bof",
                              context_byte_cap=1024)
    if not plan.accepted:
        raise ValueError(plan.refusal)
    if operation == "append":
        # The planner no longer judges fences on a bounded tail; the whole-file gate lives here.
        refuse_append_inside_open_fence(original, plan.encoding, path)
    digest = hashlib.sha256(original).hexdigest()
    if plan.source_digest != digest:
        raise ValueError("source changed while planning")
    expected = _expected_insert(plan)
    offset = plan.insertion_offset - plan.context_offset

    def generate(diagnostic):
        _reserve_model_call(model_config)
        return _model_candidate(plan, diagnostic, str(model_config["model_path"]),
                                str(model_config["cache_dir"]), float(model_config["timeout_s"]), 4096, 512)

    merged = merge_boundary(plan.input_context, offset, expected, generate,
                            max_attempts=int(model_config["max_attempts"]))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("source changed during model inference")
    return original[:plan.context_offset] + merged.candidate + original[plan.context_offset + len(plan.input_context):]


def make_boundary_generator(model_config: dict[str, Any]):
    """Build a source-preserving batch callback backed by the configured local model."""
    required = {"model_path", "cache_dir"}
    if not isinstance(model_config, dict) or not required.issubset(model_config):
        raise ValueError("model_config requires model_path and cache_dir")
    config = {**model_config, "timeout_s": model_config.get("timeout_s", 60),
              "max_attempts": model_config.get("max_attempts", 3),
              "max_model_calls": model_config.get("max_model_calls", 1000), "counter": [0]}
    if int(config["max_model_calls"]) <= 0:
        raise ValueError("max_model_calls must be positive")

    def generate(source_path, payload, operation, original_bytes):
        return generate_boundary_bytes(original_bytes, payload, operation, source_path, config)

    def initialize_budget(jobdir):
        path = Path(jobdir) / "model-budget.json"
        budget = {"max_attempts": int(config["max_model_calls"]), "used": 0}
        with path.open("xb") as stream:
            stream.write((json.dumps(budget, sort_keys=True) + "\n").encode())
            stream.flush()
            import os
            os.fsync(stream.fileno())
        config["budget_file"] = path

    generate.initialize_budget = initialize_budget
    return generate

