from __future__ import annotations


class BoundaryValidationError(ValueError):
    """Raised when a candidate changes bytes outside its approved insertion."""


def _preview(data: memoryview, offset: int, limit: int = 80) -> str:
    start = max(0, offset - limit // 2)
    end = min(len(data), start + limit)
    start = max(0, end - limit)
    return repr(bytes(data[start:end]))


def validate_insertion(
    original_context: bytes,
    candidate_context: bytes,
    insertion_offset: int,
    expected_insert: bytes,
) -> None:
    """Verify candidate is exactly the original with approved bytes inserted."""
    if not isinstance(insertion_offset, int) or not 0 <= insertion_offset <= len(original_context):
        raise BoundaryValidationError(
            f"invalid offset region at offset {insertion_offset!r}; "
            f"valid range is 0..{len(original_context)}"
        )

    expected_length = len(original_context) + len(expected_insert)
    if len(candidate_context) != expected_length:
        region = "missing payload" if len(candidate_context) < expected_length else "unexpected/duplicate payload"
        raise BoundaryValidationError(
            f"{region} region at offset {min(len(candidate_context), expected_length)}: "
            f"candidate length {len(candidate_context)}, expected {expected_length}; "
            f"preview={_preview(memoryview(candidate_context), min(len(candidate_context), expected_length))}"
        )

    original = memoryview(original_context)
    candidate = memoryview(candidate_context)
    inserted = memoryview(expected_insert)
    for index in range(insertion_offset):
        if original[index] != candidate[index]:
            raise BoundaryValidationError(
                f"prefix region mismatch at offset {index}; "
                f"expected={_preview(original, index)} actual={_preview(candidate, index)}"
            )
    for index in range(len(inserted)):
        candidate_index = insertion_offset + index
        if candidate[candidate_index] != inserted[index]:
            raise BoundaryValidationError(
                f"payload region mismatch at offset {candidate_index}; "
                f"expected={_preview(inserted, index)} actual={_preview(candidate, candidate_index)}"
            )
    suffix_start = insertion_offset + len(inserted)
    for original_index in range(insertion_offset, len(original)):
        candidate_index = suffix_start + original_index - insertion_offset
        if original[original_index] != candidate[candidate_index]:
            raise BoundaryValidationError(
                f"suffix region mismatch at offset {candidate_index}; "
                f"expected={_preview(original, original_index)} actual={_preview(candidate, candidate_index)}"
            )
