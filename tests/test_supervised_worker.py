from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from fastedit.inference.supervised_worker import (
    WorkerCancelled,
    WorkerFailure,
    WorkerTimeout,
    supervised_call,
)


def echo(request):
    return {"value": request["value"]}


def hang(request):
    time.sleep(30)
    return {}


def crash(request):
    os._exit(7)


def malformed(request):
    return [1, 2]


def oversized(request):
    return {"value": "x" * 4096}


def non_json(request):
    return {"value": object()}


def lock_then_hang(request):
    from pathlib import Path

    from fastedit.file_lock import acquire_edit_lock

    with acquire_edit_lock(Path(request["target"])):
        Path(request["ready"]).touch()
        time.sleep(30)


def test_complete_worker():
    assert supervised_call(echo, {"value": 1}, 5, 1024) == {"value": 1}


def test_request_too_large_rejected_before_spawn():
    with pytest.raises(ValueError, match="byte limit"):
        supervised_call(echo, {"value": "x" * 4096}, 5, 128)


def test_hang_times_out_and_is_reaped():
    with pytest.raises(WorkerTimeout):
        supervised_call(hang, {}, 0.2, 1024)


@pytest.mark.parametrize("worker", [crash, malformed, oversized, non_json])
def test_invalid_worker_results_fail(worker):
    with pytest.raises(WorkerFailure):
        supervised_call(worker, {}, 5, 128)


def test_cancellation():
    event = threading.Event()
    timer = threading.Timer(0.2, event.set)
    timer.start()
    try:
        with pytest.raises(WorkerCancelled):
            supervised_call(hang, {}, 5, 1024, event)
    finally:
        timer.cancel()


def test_killed_worker_releases_lock(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FASTEDIT_LOCK_DIR", str(tmp_path / "locks"))
    target, ready = tmp_path / "target", tmp_path / "ready"
    target.touch()
    with pytest.raises(WorkerTimeout):
        supervised_call(lock_then_hang, {"target": str(target), "ready": str(ready)}, 1, 1024)
    assert ready.exists()
    from fastedit.file_lock import acquire_edit_lock

    with acquire_edit_lock(target):
        pass


def test_no_stale_protocol_directories():
    scratch = Path(__file__).resolve().parents[1] / ".scratch"
    before = set(scratch.glob("fastedit-worker-*")) if scratch.exists() else set()
    for _ in range(3):
        supervised_call(echo, {"value": 2}, 5, 1024)
    after = set(scratch.glob("fastedit-worker-*")) if scratch.exists() else set()
    assert after == before
