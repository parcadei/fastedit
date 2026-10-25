from __future__ import annotations

import os

import pytest

from fastedit.inference.boundary_edit import edit_boundary
from fastedit.inference.boundary_merge import BoundaryMergeError


@pytest.fixture
def target(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"base\n")
    return path


def test_append_and_prepend_exact_bytes(target):
    def app(context, payload, operation, diagnostic):
        return context + payload.encode()

    edit_boundary(target, "tail", "append", generate=app)
    assert target.read_bytes() == b"base\ntail"

    def pre(context, payload, operation, diagnostic):
        return payload.encode() + b"\n" + context

    edit_boundary(target, "head", "prepend", generate=pre)
    assert target.read_bytes() == b"head\nbase\ntail"


def test_rejects_bad_candidate_without_writing(target):
    before = target.read_bytes()
    with pytest.raises(BoundaryMergeError):
        edit_boundary(target, "tail", "append", generate=lambda *args: b"hallucination")
    assert target.read_bytes() == before


def test_crlf_bom_and_mode(target):
    target.write_bytes(b"\xef\xbb\xbfbase\r\n")
    target.chmod(0o640)

    def generate(context, payload, operation, diagnostic):
        return context + payload.encode()

    edit_boundary(target, "tail", "append", generate=generate)
    assert target.read_bytes() == b"\xef\xbb\xbfbase\r\ntail"
    assert os.stat(target).st_mode & 0o777 == 0o640


def test_rejects_unsupported_json_placement(target):
    before = target.read_bytes()
    with pytest.raises(ValueError):
        edit_boundary(target, '"x": 1', "append", placement="json-object", generate=lambda *args: b"")
    assert target.read_bytes() == before
