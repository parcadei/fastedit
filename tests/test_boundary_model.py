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
    assert [event[0] for event in events] == ["acquire", "construct", "generate", "release"]
    assert events[1][1:] == (str(model), str(cache), 12)
    assert set(result) == {"merged_code", "tokens", "latency", "truncated"}
    assert result["merged_code"] == "updated"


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
    assert events[1][3] == 7
