"""Add isolated, measured requests to the pinned llama_cpp.server application.

Normal /v1 routes remain upstream routes. /h3 requests share upstream's model
lock, clear both saved-state and live KV caches, and report actual prompt eval.
Run with the same arguments as `python -m llama_cpp.server`.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import math
import time
from pathlib import Path
from typing import Any, Callable

POLICY = "clear_context_per_request"
VERSION = "llama-cpp-python==0.3.35"
PROTOCOL = 1
MEASUREMENT_PATH = "/h3/v1/chat/completions"
CAPABILITIES_PATH = "/h3/capabilities"


def measured_completion(llama: Any, kwargs: dict, *, synchronize: Callable[[], None],
                        clock: Callable[[], float] = time.perf_counter) -> dict:
    """Called under the upstream request lock; weights stay loaded throughout."""
    if kwargs.get("stream"):
        raise ValueError("H3 requires a complete non-streaming response")
    previous_tokens = llama.n_tokens
    llama.set_cache(None)  # Disables saved state restore in _create_completion.
    llama.reset()  # Clears Python token bookkeeping used for prefix matching.
    llama._ctx.kv_cache_clear()  # Clears the native memory, not just the counter.
    synchronize()
    if llama.n_tokens != 0:
        raise RuntimeError("Reset left tokens in the model context")

    original_eval = llama.eval
    had_instance_eval = "eval" in vars(llama)
    previous_instance_eval = vars(llama).get("eval")
    evaluations = []

    def observe_eval(tokens):
        # The first eval receives the entire uncached prompt. It may internally
        # split into many batches, including a one-token final batch; timing
        # that call avoids treating that last token as generated output.
        if evaluations:
            return original_eval(tokens)
        started = clock()
        result = original_eval(tokens)
        synchronize()
        evaluations.append({"prompt_eval_ms": (clock() - started) * 1000,
                            "prompt_tokens_evaluated": len(tokens)})
        return result

    llama.eval = observe_eval
    try:
        response = llama.create_chat_completion(**kwargs)
    finally:
        if had_instance_eval:
            llama.eval = previous_instance_eval
        else:
            del llama.eval
    if not isinstance(response, dict) or not evaluations:
        raise RuntimeError("No prompt evaluation was observed")
    measurement = evaluations[0]
    if not math.isfinite(measurement["prompt_eval_ms"]) or measurement["prompt_eval_ms"] <= 0:
        raise RuntimeError("Invalid synchronized prompt evaluation time")
    prompt_tokens = response["usage"]["prompt_tokens"]
    response["h3_prompt"] = {
        "protocol": PROTOCOL, "policy": POLICY, "server_version": VERSION,
        "context_reset": True, "previous_context_tokens": previous_tokens,
        "prompt_tokens": prompt_tokens, **measurement,
        "cached_prompt_tokens": prompt_tokens - measurement["prompt_tokens_evaluated"],
    }
    return response


def add_measurement_routes(app: Any) -> Any:
    """Install an extra route; preserve stock serialization on ordinary routes."""
    import llama_cpp
    from fastapi import HTTPException, Request
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse
    from llama_cpp.server import app as upstream
    from llama_cpp.server.types import CreateChatCompletionRequest

    async def capabilities():
        return {"protocol": PROTOCOL, "policy": POLICY, "server_version": VERSION,
                "measurement_path": MEASUREMENT_PATH,
                "gpu_offload": bool(llama_cpp.llama_supports_gpu_offload()),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    async def completion(request):
        raw = await request.json()
        if (not isinstance(raw, dict) or raw.get("stream")
                or any(raw.get(key) is not None for key in ("response_format", "grammar", "tools"))
                or any(message.get("role") == "system" for message in raw.get("messages", []))):
            raise HTTPException(400, "H3 accepts non-streaming chat without system or format controls")
        body = CreateChatCompletionRequest.model_validate(raw)
        kwargs = body.model_dump(exclude={"n", "logit_bias_type", "user", "min_tokens"})
        async with contextlib.asynccontextmanager(upstream.get_llama_proxy)() as proxy:
            llama = upstream.prepare_request_resources(body, proxy, body.model, kwargs)
            if await request.is_disconnected():
                raise HTTPException(400, "Client disconnected before H3 generation")
            result = await run_in_threadpool(
                measured_completion, llama, kwargs,
                synchronize=lambda: llama_cpp.llama_synchronize(llama.ctx),
            )
            # A JSONResponse preserves diagnostics that the stock response model
            # would otherwise strip. It does not constrain the model's output.
            return JSONResponse(result)

    # Resolve the locally imported Request despite postponed annotations.
    completion.__annotations__["request"] = Request
    app.add_api_route(CAPABILITIES_PATH, capabilities, methods=["GET"])
    app.add_api_route(MEASUREMENT_PATH, completion, methods=["POST"])
    return app


def main() -> None:
    version = importlib.metadata.version("llama-cpp-python")
    if f"llama-cpp-python=={version}" != VERSION:
        raise SystemExit(f"H3 instrumentation requires {VERSION}; found {version}")
    from llama_cpp.server import __main__ as upstream_cli

    create_app = upstream_cli.create_app

    def instrumented_app(*args, **kwargs):
        return add_measurement_routes(create_app(*args, **kwargs))

    # Reuse the pinned CLI and its settings parsing without editing the package.
    upstream_cli.create_app = instrumented_app
    upstream_cli.main()


if __name__ == "__main__":
    main()
