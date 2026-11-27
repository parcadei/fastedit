from __future__ import annotations

import inspect
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_DEFAULT_MLX_MEMORY_BYTES = 4 * 1024**3
_MAX_MLX_CACHE_BYTES = 256 * 1024**2


def model_worker(request: dict[str, Any]) -> dict[str, Any]:
    """Run one bounded merge in an isolated supervised worker process.

    Request fields: original_context, snippet, language, model_path,
    max_input_tokens, reserve_output_tokens, max_new_tokens, cache_dir.
    """
    required = (
        "original_context", "snippet", "language", "model_path",
        "max_input_tokens", "reserve_output_tokens", "max_new_tokens",
        "cache_dir",
    )
    missing = [key for key in required if key not in request]
    if missing:
        raise ValueError(f"missing model worker request fields: {', '.join(missing)}")
    original = request["original_context"]
    snippet = request["snippet"]
    if not isinstance(original, str) or not isinstance(snippet, str):
        raise TypeError("original_context and snippet must be strings")
    model_path = Path(request["model_path"]).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f"local model path does not exist: {model_path}; downloads are disabled")
    cache_dir = Path(request["cache_dir"]).expanduser()
    if not cache_dir.is_absolute():
        raise ValueError("cache_dir must be an explicit absolute path")
    max_input = _positive_int(request["max_input_tokens"], "max_input_tokens")
    reserve = _positive_int(request["reserve_output_tokens"], "reserve_output_tokens")
    generation_cap = _positive_int(request["max_new_tokens"], "max_new_tokens")

    # The lease covers construction, prompt sizing, generation, and release.
    from ..resource_hub import acquire_model_slot
    with acquire_model_slot(file=str(model_path)):
        from .merge import build_prompt
        from .mlx_engine import MLXEngine
        mx = _load_mlx_memory_api()
        memory_cap = _mlx_memory_cap(mx, request.get("max_memory_bytes"))
        _apply_mlx_memory_limits(mx, memory_cap)
        constructor_cap = min(generation_cap, reserve)
        kwargs = _engine_kwargs(MLXEngine, str(model_path), str(cache_dir), constructor_cap)
        engine = MLXEngine(**kwargs)
        try:
            messages = build_prompt(original, snippet)
            prompt = engine.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            prompt_tokens = len(engine.tokenizer.encode(prompt))
            context_limit = _effective_context_limit(engine.model, engine.tokenizer)
            allowed_input = min(max_input, context_limit - reserve)
            if allowed_input < 1 or prompt_tokens > allowed_input:
                raise ValueError(
                    f"prompt requires {prompt_tokens} tokens; allowed input is {allowed_input} "
                    f"(context limit {context_limit}, output reserve {reserve})"
                )
            if prompt_tokens + reserve > context_limit:
                raise ValueError(
                    f"prompt requires {prompt_tokens} tokens plus output reserve {reserve} "
                    f"within context limit {context_limit}"
                )
            start = time.perf_counter()
            result = engine.merge_auto(original, snippet, request["language"])
            latency_ms = (time.perf_counter() - start) * 1000
            return {
                "merged_code": result.merged_code,
                "tokens": result.tokens_generated,
                "latency": latency_ms,
                "truncated": result.truncated,
            }
        finally:
            release = getattr(engine, "close", None)
            if callable(release):
                release()


def _load_mlx_memory_api() -> Any:
    try:
        import mlx.core as mx
    except ImportError as error:
        raise RuntimeError("MLX memory limits are required for the MLX model worker") from error
    if not callable(getattr(mx, "set_memory_limit", None)) or not callable(getattr(mx, "set_cache_limit", None)):
        raise RuntimeError("installed MLX does not support required memory and cache limits")  # noqa: TRY004 -- missing backend capability, not invalid user type
    return mx


def _mlx_memory_cap(mx: Any, requested: Any = None) -> int:
    """Choose a conservative cap, never exceeding an explicit request or device recommendation."""
    recommended = None
    device_info = getattr(mx, "device_info", None)
    if not callable(device_info):
        metal = getattr(mx, "metal", None)
        device_info = getattr(metal, "device_info", None)
    if callable(device_info):
        try:
            info = device_info()
            value = info.get("recommendedMaxWorkingSetSize") if isinstance(info, dict) else None
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                recommended = value
        except (RuntimeError, ValueError, AttributeError) as error:
            logger.warning("MLX device memory recommendation unavailable; using conservative memory cap: %s", error)
    cap = min(_DEFAULT_MLX_MEMORY_BYTES, recommended // 2) if recommended else _DEFAULT_MLX_MEMORY_BYTES
    if requested is not None:
        requested = _positive_int(requested, "max_memory_bytes")
        cap = min(cap, requested)
    return max(1, cap)


def _apply_mlx_memory_limits(mx: Any, memory_cap: int) -> None:
    if not callable(getattr(mx, "set_memory_limit", None)) or not callable(
        getattr(mx, "set_cache_limit", None)
    ):
        raise RuntimeError("installed MLX does not support required memory and cache limits")  # noqa: TRY004 -- missing backend capability, not invalid user type
    try:
        mx.set_memory_limit(memory_cap)
        mx.set_cache_limit(min(memory_cap, _MAX_MLX_CACHE_BYTES))
    except Exception as error:
        raise RuntimeError(f"failed to apply required MLX memory limits: {error}") from error


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _effective_context_limit(model: Any, tokenizer: Any) -> int:
    """Take the strictest declared context limit exposed by model/tokenizer."""
    candidates: list[int] = []
    for source in (tokenizer, getattr(model, "args", None), model):
        if source is None:
            continue
        for name in ("model_max_length", "max_position_embeddings", "max_seq_len", "context_length", "n_positions"):
            value = getattr(source, name, None)
            if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 10**9:
                candidates.append(value)
    if not candidates:
        raise ValueError("model/tokenizer does not expose an effective context limit")
    return min(candidates)


def _engine_kwargs(engine_type: type, model_path: str, cache_dir: str, cap: int) -> dict[str, Any]:
    """Pass only constructor-supported options; fail if finite generation cap is unsupported."""
    parameters = inspect.signature(engine_type).parameters
    kwargs: dict[str, Any] = {"model_path": model_path, "cache_dir": cache_dir}
    if "max_tokens" not in parameters:
        raise TypeError("MLXEngine constructor does not support max_tokens")
    kwargs["max_tokens"] = cap
    return kwargs
