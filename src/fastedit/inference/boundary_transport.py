"""Transport existing trailing whitespace safely through generated edits."""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable

_TRAILING_WHITESPACE = re.compile(rb"(?<=[^\r\n])[ \t]+(?=\r?$)", re.MULTILINE)


def protect_existing_whitespace(
    prefix: bytes, suffix: bytes, payload: bytes
) -> tuple[bytes, bytes, Callable[[bytes], bytes]]:
    """Replace trailing spaces/tabs in old segments with collision-free markers.

    The returned decoder requires every generated marker to occur exactly once,
    rejects markers with the same nonce but unknown indices, and restores original
    whitespace byte-for-byte.
    """
    originals: list[bytes] = []
    nonce: str
    while True:
        nonce = secrets.token_hex(16)
        marker_prefix = f"__FASTEDIT_WS_{nonce}_".encode("ascii")
        if all(marker_prefix not in value for value in (prefix, suffix, payload)):
            break

    def protect(segment: bytes) -> bytes:
        def replace(match: re.Match[bytes]) -> bytes:
            marker = marker_prefix + str(len(originals)).encode("ascii") + b"__"
            originals.append(match.group(0))
            return marker

        return _TRAILING_WHITESPACE.sub(replace, segment)

    encoded_prefix = protect(prefix)
    encoded_suffix = protect(suffix)
    known = [marker_prefix + str(index).encode("ascii") + b"__" for index in range(len(originals))]
    marker_pattern = re.compile(re.escape(marker_prefix) + rb"[0-9]+__")

    def decode(output: bytes) -> bytes:
        for marker in known:
            if output.count(marker) != 1:
                raise ValueError("each whitespace marker must appear exactly once")
        if any(match.group(0) not in known for match in marker_pattern.finditer(output)):
            raise ValueError("unknown whitespace marker")
        for marker, whitespace in zip(known, originals, strict=True):
            output = output.replace(marker, whitespace)
        return output

    return encoded_prefix, encoded_suffix, decode
