from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from .boundary_validation import BoundaryValidationError, validate_insertion


@dataclass(frozen=True, slots=True)
class BoundaryMergeResult:
    candidate: bytes
    attempts: int
    retries: int


class BoundaryMergeError(RuntimeError):
    def __init__(self, attempts: int, last_reason: str):
        self.attempts = attempts
        self.last_reason = last_reason
        super().__init__(f"Boundary merge failed after {attempts} attempt(s): {last_reason}")


def merge_boundary(
    original_context: bytes,
    insertion_offset: int,
    expected_insert: bytes,
    generate: Callable[[str | None], bytes],
    max_attempts: int = 3,
    deadline: float | None = None,
) -> BoundaryMergeResult:
    """Generate and validate candidates until success or bounded exhaustion.

    ``deadline`` is an absolute ``time.monotonic()`` deadline. ``generate`` must
    enforce its own hard timeout: this coordinator cannot preempt a running call.
    """
    if type(original_context) is not bytes or type(expected_insert) is not bytes:
        raise TypeError("contexts and insertion must be bytes")
    if not callable(generate):
        raise TypeError("generate must be callable")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    if deadline is not None and (not isinstance(deadline, (int, float)) or not math.isfinite(deadline)):
        raise ValueError("deadline must be finite")

    seen: dict[str, str] = {}
    diagnostic: str | None = None
    last_reason = "no candidate generated"
    for attempt in range(1, max_attempts + 1):
        if deadline is not None and time.monotonic() >= deadline:
            raise BoundaryMergeError(attempt - 1, "deadline exceeded")
        candidate = generate(diagnostic)
        if deadline is not None and time.monotonic() >= deadline:
            raise BoundaryMergeError(attempt, "deadline exceeded")
        if type(candidate) is not bytes:
            last_reason = "malformed candidate type"
            fingerprint = hashlib.sha256(repr(type(candidate)).encode()).hexdigest()
        elif len(candidate) > len(original_context) + len(expected_insert) + 1024:
            last_reason = "candidate exceeds size limit"
            fingerprint = hashlib.sha256(candidate).hexdigest()
        else:
            fingerprint = hashlib.sha256(candidate).hexdigest()
            try:
                validate_insertion(original_context, candidate, insertion_offset, expected_insert)
            except BoundaryValidationError as exc:
                last_reason = str(exc)
            else:
                return BoundaryMergeResult(candidate, attempt, attempt - 1)
        if fingerprint in seen:
            raise BoundaryMergeError(attempt, f"repeated/cyclic candidate: {last_reason}")
        seen[fingerprint] = last_reason
        diagnostic = last_reason
    raise BoundaryMergeError(max_attempts, last_reason)
