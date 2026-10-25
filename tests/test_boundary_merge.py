from __future__ import annotations

import pytest

from fastedit.inference.boundary_merge import BoundaryMergeError, merge_boundary


def test_good_first_try():
    result = merge_boundary(b"abc", 1, b"X", lambda _: b"aXbc")
    assert (result.candidate, result.attempts, result.retries) == (b"aXbc", 1, 0)


def test_retry_then_good():
    answers = iter((b"bad", b"aXbc"))
    diagnostics = []
    result = merge_boundary(b"abc", 1, b"X", lambda d: (diagnostics.append(d), next(answers))[1])
    assert result.attempts == 2 and result.retries == 1
    assert diagnostics[0] is None and diagnostics[1]


def test_repeated_bad_candidate_stops():
    with pytest.raises(BoundaryMergeError, match="repeated/cyclic"):
        merge_boundary(b"abc", 1, b"X", lambda _: b"bad")


def test_a_b_a_cycle_stops():
    answers = iter((b"bad-a", b"bad-b", b"bad-a"))
    with pytest.raises(BoundaryMergeError, match="repeated/cyclic") as error:
        merge_boundary(b"abc", 1, b"X", lambda _: next(answers))
    assert error.value.attempts == 3


def test_max_attempts_exhaustion():
    with pytest.raises(BoundaryMergeError) as error:
        merge_boundary(b"abc", 1, b"X", lambda _: b"bad", max_attempts=2)
    assert error.value.attempts == 2 and error.value.last_reason


def test_preexpired_deadline_does_not_call_generator():
    called = False
    def generate(_):
        nonlocal called
        called = True
        return b"aXbc"
    with pytest.raises(BoundaryMergeError, match="deadline"):
        merge_boundary(b"abc", 1, b"X", generate, deadline=0)
    assert not called


def test_deadline_after_return():
    import time
    with pytest.raises(BoundaryMergeError, match="deadline"):
        merge_boundary(b"abc", 1, b"X", lambda _: (time.sleep(0.01), b"aXbc")[1], deadline=time.monotonic() + 0.001)


@pytest.mark.parametrize("candidate", [bytearray(b"aXbc"), "aXbc", None])
def test_malformed_type(candidate):
    with pytest.raises(BoundaryMergeError, match="malformed candidate type"):
        merge_boundary(b"abc", 1, b"X", lambda _: candidate, max_attempts=1)


def test_oversized_response():
    with pytest.raises(BoundaryMergeError, match="size limit"):
        merge_boundary(b"abc", 1, b"X", lambda _: b"z" * 1030, max_attempts=1)
