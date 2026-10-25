import pytest

from fastedit.inference.boundary_transport import protect_existing_whitespace


def test_round_trips_trailing_spaces_tabs_and_newlines_as_bytes() -> None:
    prefix = b"line  \r\nutf8: \xff\t\n"
    suffix = b"end\t"
    encoded_prefix, encoded_suffix, decode = protect_existing_whitespace(prefix, suffix, b"plain")

    assert b"\r\n" in encoded_prefix
    assert b"\n" in encoded_prefix
    assert b"\xff" in encoded_prefix
    assert decode(encoded_prefix + b" generated " + encoded_suffix) == prefix + b" generated " + suffix


def test_decoder_rejects_missing_and_duplicate_markers() -> None:
    encoded_prefix, _, decode = protect_existing_whitespace(b"old  \n", b"", b"")
    marker = encoded_prefix.split(b"\n")[0]

    with pytest.raises(ValueError, match="exactly once"):
        decode(b"nothing")
    with pytest.raises(ValueError, match="exactly once"):
        decode(marker + b" " + marker)


def test_payload_and_similar_markers_remain_untouched() -> None:
    payload = b"user __FASTEDIT_WS_deadbeef_0__ text"
    encoded_prefix, encoded_suffix, decode = protect_existing_whitespace(b"", b"", payload)

    assert encoded_prefix == b""
    assert encoded_suffix == b""
    assert decode(payload) == payload
