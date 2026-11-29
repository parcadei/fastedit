"""Batch append/prepend planning: the planned insertion spliced in, with no model.

TRDD-2DHO00TW: ``fastedit job`` used to send every append/prepend through a model
that retyped the file context plus the insertion, and a candidate was accepted only
when it was byte-identical to the splice computed here. The model could only
reproduce these bytes or fail (issues 29, 30, 31), so a batch plan now stages
exactly what ``fastedit append``/``prepend`` writes (``boundary_edit.edit_boundary``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .inference.append_plan import plan_boundary_file
from .inference.boundary_edit import _expected_insert, refuse_append_inside_open_fence
from .resource_hub import acquire_heavy_slot_for_path


def generate_boundary_bytes(original: bytes, payload: str, operation: str, source_path: str | Path) -> bytes:
    """Return ``original`` with the planned append/prepend spliced in; the source is never written."""
    path = Path(source_path)
    with acquire_heavy_slot_for_path(path):
        plan = plan_boundary_file(path, payload, operation=operation,
                                  placement="eof" if operation == "append" else "bof",
                                  context_byte_cap=1024)
        if not plan.accepted:
            raise ValueError(plan.refusal)
        if operation == "append":
            # Whole-file fence gate, as in edit_boundary: a bounded tail can cut a balanced
            # fence in half and make a healthy file look unclosed (issue 30).
            refuse_append_inside_open_fence(original, plan.encoding, path)
        if plan.source_digest != hashlib.sha256(original).hexdigest():
            raise ValueError("source changed while planning")
        offset = plan.insertion_offset
        return original[:offset] + _expected_insert(plan) + original[offset:]


def make_boundary_generator():
    """Build the source-preserving callback ``create_plan`` uses for append and prepend."""

    def generate(source_path, payload, operation, original_bytes):
        return generate_boundary_bytes(original_bytes, payload, operation, source_path)

    return generate
