from __future__ import annotations

import json
import multiprocessing
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


class WorkerFailure(RuntimeError):
    """Worker exited unsuccessfully or returned an invalid protocol response."""


class WorkerTimeout(TimeoutError):
    pass


class WorkerCancelled(RuntimeError):
    pass


class _Oversized(Exception):
    pass


def _write_json(value: Any, path: str, limit: int) -> None:
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False)
    total = 0
    with open(path, "xb") as stream:
        for chunk in encoder.iterencode(value):
            data = chunk.encode("utf-8")
            total += len(data)
            if total > limit:
                raise _Oversized
            stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _child_entry(worker: Callable, request_path: str, response_path: str, limit: int) -> None:
    try:
        request = json.loads(Path(request_path).read_bytes())
        result = worker(request)
        _write_json(result, response_path, limit)
    except Exception as exc:  # noqa: BLE001 -- worker boundary must serialize ordinary execution and protocol failures
        # Serialize ordinary model failures; do not intercept KeyboardInterrupt/SystemExit.
        try:
            Path(response_path).unlink(missing_ok=True)
            _write_json(
                {"__worker_error__": type(exc).__name__, "message": str(exc)[:500]},
                response_path,
                limit,
            )
        except Exception as report_error:  # noqa: BLE001 -- reporting itself is a serialization boundary failure
            print(f"fastedit worker could not report failure: {report_error}", file=sys.stderr, flush=True)
            os._exit(1)


def _stop(process: multiprocessing.Process) -> None:
    if process.is_alive():
        process.terminate()
        process.join(0.25)
    if process.is_alive():
        kill = getattr(process, "kill", None)
        if kill is not None:
            kill()
        else:
            process.terminate()
    process.join()


def _bounded_request(request: dict[str, Any], limit: int) -> bytes:
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False)
    chunks: list[bytes] = []
    total = 0
    for chunk in encoder.iterencode(request):
        data = chunk.encode("utf-8")
        total += len(data)
        if total > limit:
            raise ValueError("request exceeds byte limit")
        chunks.append(data)
    return b"".join(chunks)


def supervised_call(
    worker: Callable[[dict[str, Any]], Any],
    request: dict[str, Any],
    timeout_s: float,
    max_response_bytes: int,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    if timeout_s <= 0 or max_response_bytes <= 0:
        raise ValueError("timeout_s and max_response_bytes must be positive")
    if not isinstance(request, dict):
        raise TypeError("request must be a JSON-safe dict")
    try:
        request_bytes = _bounded_request(request, max_response_bytes)
    except (TypeError, ValueError) as exc:
        raise ValueError("request must be JSON-safe and within the byte limit") from exc
    context = multiprocessing.get_context("spawn")
    process = None
    directory = tempfile.TemporaryDirectory(prefix="fastedit-worker-", dir=_scratch())
    request_path = Path(directory.name) / "request.json"
    response_path = Path(directory.name) / "response.json"
    try:
        request_path.write_bytes(request_bytes)
        process = context.Process(target=_child_entry, args=(worker, str(request_path), str(response_path), max_response_bytes))
        process.start()
        deadline = time.monotonic() + timeout_s
        while process.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                _stop(process)
                raise WorkerCancelled("worker cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _stop(process)
                raise WorkerTimeout(f"model worker timed out after {timeout_s:g} s")
            process.join(min(0.05, remaining))
        process.join()
        code = process.exitcode
        if code != 0:
            raise WorkerFailure(f"worker exited with code {code}")
        try:
            size = response_path.stat().st_size
        except FileNotFoundError as exc:
            raise WorkerFailure("worker produced no response") from exc
        if size > max_response_bytes:
            raise WorkerFailure("worker response exceeds byte limit")
        try:
            raw = response_path.read_bytes()
            result = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise WorkerFailure("worker response is malformed") from exc
        if not isinstance(result, dict):
            raise WorkerFailure("worker response must be a JSON object")
        if "__worker_error__" in result:
            raise WorkerFailure(f"worker failed: {result['__worker_error__']}: {result.get('message', '')}")
        return result
    finally:
        if process is not None:
            if process.is_alive():
                _stop(process)
            if process.pid is not None:
                process.close()
        directory.cleanup()


def _scratch() -> str:
    root = Path(__file__).resolve().parents[3] / ".scratch"
    root.mkdir(parents=True, exist_ok=True)
    return str(root)
