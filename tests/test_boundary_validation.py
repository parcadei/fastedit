import pytest

from fastedit.inference.boundary_validation import (
    BoundaryValidationError,
    validate_insertion,
)


@pytest.mark.parametrize(
    ("original", "offset", "insert"),
    [
        (b"abc", 3, b"!"),  # append
        (b"abc", 0, b"!"),  # prepend
        (b"abc", 1, b"!"),  # middle
        (b"\xef\xbb\xbf\xe4\xb8\xad\r\n", 3, b"\xe6\x96\\87\r\n"),
        (b"abc", 1, b""),  # deliberate no-op
    ],
)
def test_valid_insertion(original: bytes, offset: int, insert: bytes) -> None:
    candidate = original[:offset] + insert + original[offset:]
    assert validate_insertion(original, candidate, offset, insert) is None


@pytest.mark.parametrize(
    ("original", "candidate", "offset", "insert", "region"),
    [
        (b"abc", b"xbc!", 3, b"!", "prefix"),
        (b"abc", b"!axc", 0, b"!", "suffix"),
        (b"abc", b"abc", 3, b"!", "missing payload"),
        (b"abc", b"abc!!", 3, b"!", "duplicate payload"),
        (b"abc", b"abc!x", 3, b"!", "unexpected/duplicate payload"),
        (b"abc", b"a?bc", 1, b"!", "payload"),
        (b"abc", b"abc!", -1, b"!", "invalid offset"),
        (b"abc", b"abc!", 4, b"!", "invalid offset"),
    ],
)
def test_invalid_insertion(
    original: bytes, candidate: bytes, offset: int, insert: bytes, region: str
) -> None:
    with pytest.raises(BoundaryValidationError, match=region):
        validate_insertion(original, candidate, offset, insert)
