from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .inference.append_plan import plan_boundary_file
from .inference.boundary_edit import _expected_insert, _model_candidate
from .inference.boundary_merge import merge_boundary
from .resource_hub import acquire_heavy_slot_for_path


def generate_boundary_bytes(original: bytes, payload: str, operation: str, source_path: str | Path,
                            model_config: dict[str, Any]) -> bytes:
    """Plan and model a boundary insertion without modifying its source."""
    path = Path(source_path)
    with acquire_heavy_slot_for_path(path):
        return _generate_boundary_bytes(original, payload, operation, path, model_config)


def _generate_boundary_bytes(original: bytes, payload: str, operation: str, path: Path,
                             model_config: dict[str, Any]) -> bytes:
    plan = plan_boundary_file(path, payload, operation=operation,
                              placement="eof" if operation == "append" else "bof",
                              context_byte_cap=1024)
    if not plan.accepted:
        raise ValueError(plan.refusal)
    digest = hashlib.sha256(original).hexdigest()
    if plan.source_digest != digest:
        raise ValueError("source changed while planning")
    expected = _expected_insert(plan)
    offset = plan.insertion_offset - plan.context_offset

    def generate(diagnostic):
        if model_config["counter"][0] >= model_config["max_model_calls"]:
            raise RuntimeError("maximum model calls exhausted")
        model_config["counter"][0] += 1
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

    return generate
