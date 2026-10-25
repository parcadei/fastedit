from __future__ import annotations

import json

import pytest

from fastedit.batch_boundary import _reserve_model_call, make_boundary_generator


def _generator(max_calls=1):
    return make_boundary_generator({"model_path": "unused", "cache_dir": "unused", "max_model_calls": max_calls})


def test_budget_initializes_with_zero_used(tmp_path):
    generate = _generator(3)
    generate.initialize_budget(tmp_path)
    assert json.loads((tmp_path / "model-budget.json").read_text()) == {"max_attempts": 3, "used": 0}


def test_budget_limit_rejects_second_reservation(tmp_path):
    generate = _generator()
    generate.initialize_budget(tmp_path)
    config = {"budget_file": tmp_path / "model-budget.json", "max_model_calls": 1}
    _reserve_model_call(config)
    with pytest.raises(RuntimeError, match="maximum model calls exhausted"):
        _reserve_model_call(config)
    assert json.loads((tmp_path / "model-budget.json").read_text())["used"] == 1


def test_missing_budget_after_initialization_fails_closed(tmp_path):
    generate = _generator()
    generate.initialize_budget(tmp_path)
    path = tmp_path / "model-budget.json"
    path.unlink()
    with pytest.raises(RuntimeError, match="model budget missing or malformed"):
        _reserve_model_call({"budget_file": path, "max_model_calls": 1})


def test_failed_generation_reservation_is_charged(tmp_path, monkeypatch):
    from fastedit import batch_boundary

    source = tmp_path / "source.py"
    source.write_text("value = 1\n")
    generate = _generator()
    generate.initialize_budget(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("model failed")

    monkeypatch.setattr(batch_boundary, "plan_boundary_file", lambda *args, **kwargs: type("Plan", (), {
        "accepted": True, "source_digest": __import__("hashlib").sha256(source.read_bytes()).hexdigest(),
        "insertion_offset": 0, "context_offset": 0, "input_context": b"", "refusal": None,
    })())
    monkeypatch.setattr(batch_boundary, "_expected_insert", lambda plan: b"payload")
    monkeypatch.setattr(batch_boundary, "_model_candidate", fail)
    with pytest.raises(RuntimeError, match="model failed"):
        generate(source, "payload", "prepend", source.read_bytes())
    assert json.loads((tmp_path / "model-budget.json").read_text())["used"] == 1
