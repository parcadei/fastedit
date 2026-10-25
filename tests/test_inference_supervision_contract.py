"""Hermetic tests for proposed supervisor properties, not production capability.

These tests demonstrate cancellation/reaping and kernel-lock cleanup semantics
using generic Python primitives; they do not exercise FastEdit supervision.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

import pytest

from fastedit.file_lock import acquire_edit_lock


def test_future_timeout_does_not_cancel_running_thread() -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def job() -> None:
        started.set()
        release.wait()
        finished.set()

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(job)
    try:
        assert started.wait(1)
        with pytest.raises(TimeoutError):
            future.result(timeout=0.05)
        assert not future.done()
        assert not finished.is_set()
    finally:
        release.set()
        future.result(timeout=1)
        executor.shutdown(wait=True, cancel_futures=True)
    assert finished.is_set()


def test_subprocess_long_job_is_killed_and_reaped_at_deadline() -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=0.1)
    finally:
        if process.poll() is None:
            process.kill()
        assert process.wait(timeout=2) is not None
    assert process.poll() is not None


def test_crashed_child_releases_kernel_file_lock(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.touch()
    lock_dir = tmp_path / "locks"
    child_code = (
        "import os, sys, time; from pathlib import Path; "
        "from fastedit.file_lock import acquire_edit_lock; "
        "p=Path(sys.argv[1]); os.environ['FASTEDIT_LOCK_DIR']=sys.argv[2]; "
        "cm=acquire_edit_lock(p); cm.__enter__(); print('locked', flush=True); time.sleep(30)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", child_code, str(target), str(lock_dir)],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        child.kill()
        assert child.wait(timeout=2) is not None
        with acquire_edit_lock(target):
            pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
        if child.stdout:
            child.stdout.close()
        if child.stderr:
            child.stderr.close()
