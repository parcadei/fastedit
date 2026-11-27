from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastedit.inference import boundary_model


class Tokenizer:
    model_max_length = 100
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "rendered prompt"

    def encode(self, text, **kwargs):
        return list(range(10 if text == "rendered prompt" else 2))


class Result:
    merged_code = "updated"
    tokens_generated = 3
    latency_ms = 4.0
    truncated = False


def setup(monkeypatch, tmp_path, events):
    model = tmp_path / "model"
    model.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()

    class Engine:
        def __init__(self, model_path, cache_dir, max_tokens):
            events.append(("construct", model_path, cache_dir, max_tokens))
            self.model = SimpleNamespace(args=SimpleNamespace(max_position_embeddings=100))
            self.tokenizer = Tokenizer()

        def merge_auto(self, original, snippet, language):
            events.append(("generate", original, snippet, language))
            return Result()

    class Lease:
        def __enter__(self):
            events.append(("acquire",))

        def __exit__(self, *args):
            events.append(("release",))

    monkeypatch.setattr("fastedit.resource_hub.acquire_model_slot", lambda **kw: Lease())
    monkeypatch.setattr("fastedit.inference.mlx_engine.MLXEngine", Engine)
    monkeypatch.setattr(
        boundary_model,
        "_load_mlx_memory_api",
        lambda: SimpleNamespace(
            set_memory_limit=lambda limit: events.append(("memory_limit", limit)),
            set_cache_limit=lambda limit: events.append(("cache_limit", limit)),
        ),
    )
    return model, cache


def request(model, cache, **overrides):
    return {
        "original_context": "source", "snippet": "change", "language": "python",
        "model_path": str(model), "cache_dir": str(cache),
        "max_input_tokens": 50, "reserve_output_tokens": 20, "max_new_tokens": 12,
        **overrides,
    }


def test_acquires_before_engine_and_returns_shape(monkeypatch, tmp_path):
    events = []
    model, cache = setup(monkeypatch, tmp_path, events)
    result = boundary_model.model_worker(request(model, cache))
    assert [event[0] for event in events] == ["acquire", "memory_limit", "cache_limit", "construct", "generate", "release"]
    assert events[3][1:] == (str(model), str(cache), 12)
    assert set(result) == {"merged_code", "tokens", "latency", "truncated"}
    assert result["merged_code"] == "updated"


def test_device_memory_info_prefers_modern_api_and_falls_back(monkeypatch):
    calls = []
    modern = SimpleNamespace(
        device_info=lambda: calls.append("modern") or {"recommendedMaxWorkingSetSize": 8 * 1024**3},
        metal=SimpleNamespace(device_info=lambda: calls.append("legacy") or {"recommendedMaxWorkingSetSize": 2 * 1024**3}),
    )
    assert boundary_model._mlx_memory_cap(modern) == 4 * 1024**3
    assert calls == ["modern"]

    calls.clear()
    legacy = SimpleNamespace(
        metal=SimpleNamespace(device_info=lambda: calls.append("legacy") or {"recommendedMaxWorkingSetSize": 2 * 1024**3}),
    )
    assert boundary_model._mlx_memory_cap(legacy) == 1024**3
    assert calls == ["legacy"]


def test_rejects_prompt_overflow_before_generation(monkeypatch, tmp_path):
    events = []
    model, cache = setup(monkeypatch, tmp_path, events)
    with pytest.raises(ValueError, match="prompt requires 10"):
        boundary_model.model_worker(request(model, cache, max_input_tokens=9))
    assert not any(event[0] == "generate" for event in events)


def test_missing_local_model_refuses(monkeypatch, tmp_path):
    events = []
    with pytest.raises(FileNotFoundError, match="downloads are disabled"):
        boundary_model.model_worker(request(tmp_path / "missing", tmp_path))
    assert not events


def test_generation_cap_is_bounded_by_reserved_output(monkeypatch, tmp_path):
    events = []
    model, cache = setup(monkeypatch, tmp_path, events)
    boundary_model.model_worker(request(model, cache, max_new_tokens=50, reserve_output_tokens=7))
    assert events[3][3] == 7


@pytest.mark.parametrize("requested", [1000, 16 * 1024**3])
def test_memory_limit_applied_before_engine_and_request_is_capped(monkeypatch, tmp_path, requested):
    events = []
    model, cache = setup(monkeypatch, tmp_path, events)
    boundary_model.model_worker(request(model, cache, max_memory_bytes=requested))
    assert [event[0] for event in events] == ["acquire", "memory_limit", "cache_limit", "construct", "generate", "release"]
    assert events[1] == ("memory_limit", min(requested, 4 * 1024**3))
    assert events[2] == ("cache_limit", min(requested, 256 * 1024**2))


@pytest.mark.parametrize("requested", [-1, 0, 1.5, True, "1000"])
def test_invalid_memory_limit_refuses(monkeypatch, tmp_path, requested):
    events = []
    model, cache = setup(monkeypatch, tmp_path, events)
    with pytest.raises(ValueError, match="max_memory_bytes must be a positive integer"):
        boundary_model.model_worker(request(model, cache, max_memory_bytes=requested))
    assert not any(event[0] == "construct" for event in events)


def test_missing_memory_limit_capability_is_clear(monkeypatch, tmp_path):
    events = []
    model, cache = setup(monkeypatch, tmp_path, events)
    monkeypatch.setattr(boundary_model, "_load_mlx_memory_api", lambda: SimpleNamespace(set_memory_limit=lambda _: None))
    with pytest.raises(RuntimeError, match="does not support required memory and cache limits"):
        boundary_model.model_worker(request(model, cache))
    assert not any(event[0] == "construct" for event in events)
