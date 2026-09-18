"""Versioned parameters, validated before any model call."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml


def validate_config(value: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(value)
    expected = {"run_id", "model_profile", "retrieval", "journal", "prompts", "generation", "transport", "models"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"Generation config requires exactly {sorted(expected)}")
    for key in ("run_id", "model_profile", "journal"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be nonempty text")
    if type(config["retrieval"]) is not bool:
        raise ValueError("retrieval must be boolean")
    prompts = config["prompts"]
    if not isinstance(prompts, dict) or set(prompts) != {"rag", "no_retrieval", "repair"}:
        raise ValueError("Three versioned prompt paths are required")
    if any(not isinstance(p, str) or not p.strip() for p in prompts.values()):
        raise ValueError("Prompt paths must be nonempty strings")
    settings = config["generation"]
    if not isinstance(settings, dict) or set(settings) != {
        "temperature", "max_tokens", "seed", "structural_retries",
    }:
        raise ValueError("Unknown or missing generation parameters")
    if type(settings["temperature"]) not in (int, float) or settings["temperature"] != 0:
        raise ValueError("The comparison protocol requires temperature=0")
    for key, expected_value in (("max_tokens", 512), ("structural_retries", 1)):
        if type(settings[key]) is not int or settings[key] != expected_value:
            raise ValueError(f"The comparison protocol requires {key}={expected_value}")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**31:
        raise ValueError("seed must be an integer in [0, 2**31)")
    transport = config["transport"]
    if not isinstance(transport, dict) or set(transport) != {
        "timeout_seconds", "max_attempts", "initial_delay_seconds", "max_delay_seconds",
    }:
        raise ValueError("Unknown or missing transport parameters")
    if type(transport["max_attempts"]) is not int or transport["max_attempts"] < 1:
        raise ValueError("max_attempts must be a positive integer")
    for key in ("timeout_seconds", "initial_delay_seconds", "max_delay_seconds"):
        number = transport[key]
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if transport["max_delay_seconds"] < transport["initial_delay_seconds"]:
        raise ValueError("max_delay_seconds cannot be less than initial_delay_seconds")
    models = config["models"]
    if not isinstance(models, dict) or config["model_profile"] not in models:
        raise ValueError("Unknown model_profile")
    for name, model in models.items():
        required = {"provider", "model", "endpoint", "api_key_env", "seed_supported"}
        provider = model.get("provider") if isinstance(model, dict) else None
        extras = {"bielik": {"deployment"}, "openai": {"reasoning_effort"},
                  "anthropic": {"api_version"}, "gemini": set()}
        if provider not in extras or not required <= set(model) or set(model) - required - extras[provider]:
            raise ValueError(f"Unknown or missing model parameters: {name}")
        for key in ("model", "endpoint"):
            if not isinstance(model[key], str) or not model[key].strip():
                raise ValueError(f"{name}.{key} must be nonempty text")
        endpoint = urlsplit(model["endpoint"])
        if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname
                or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
            raise ValueError("Endpoint must be HTTP(S), without credentials or query parameters")
        if endpoint.scheme == "http" and endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Nonlocal API endpoints must use HTTPS")
        if type(model["seed_supported"]) is not bool:
            raise ValueError("seed_supported must be boolean")
        if provider == "anthropic":
            if model["seed_supported"] or not isinstance(model.get("api_version"), str):
                raise ValueError("Anthropic requires api_version and has no seed parameter")
        if provider == "bielik":
            validate_bielik_deployment(model.get("deployment"))
        if provider == "openai" and model.get("reasoning_effort", "none") != "none":
            raise ValueError("This protocol uses reasoning_effort=none for OpenAI")
        if provider == "gemini" and not endpoint.path.endswith(f'/{model["model"]}:generateContent'):
            raise ValueError("Gemini endpoint must match its configured model")
        env_name = model["api_key_env"]
        if not (provider == "bielik" and env_name is None):
            if not isinstance(env_name, str) or not env_name.isidentifier():
                raise ValueError("api_key_env must name an environment variable, not contain a key")
    return config


# Inference-server settings that can change what the model outputs, as opposed to
# how fast it produces it. Recorded in the deployment manifest because a frozen
# configuration has to pin them: two runs differing in any of these are not the
# same configuration, however identical the rest of the file looks.
RUNTIME_KEYS = {
    # The window. Too small a value does not fail: the server silently drops the
    # head of the prompt or shifts context mid-generation, and the model answers
    # without part of its own instruction. Measured on this project: at 4096 the
    # longest RAG prompt reached the server as 3655 tokens instead of 4827.
    "context_window": int,
    # Batch and micro-batch for prompt processing. Kept because a different
    # reduction order changes the arithmetic, not because it changes speed.
    "batch_size": int,
    # Both change the numerics of attention and of the cache respectively.
    "flash_attention": str,
    "kv_cache_type": str,
    # How much of the model the accelerator holds. A different split is a
    # different computation, so a run on GPU and a run partly on CPU are not
    # comparable even with identical weights.
    "gpu_layers": int,
}
OPTIONAL_RUNTIME_KEYS = {"micro_batch_size": int}

# Answer cap adopted for the study. The window has to hold the prompt and the answer, so a
# manifest whose window barely exceeds this is almost certainly wrong.
ANSWER_TOKENS = 512


def validate_bielik_deployment(deployment: Any) -> None:
    """The four-bit manifest, now including how the server was run.

    The three original keys are unchanged. The runtime block is nested rather
    than flattened alongside them so the distinction stays visible: the first
    three say which weights, the block says how they were executed.
    """
    if (not isinstance(deployment, dict) or deployment.get("quantization_bits") != 4
            or set(deployment) != {"quantization_bits", "weights_sha256",
                                   "server_version", "runtime"}):
        raise ValueError("Bielik requires an explicit four-bit deployment manifest "
                         "with a runtime block")
    runtime = deployment["runtime"]
    if (not isinstance(runtime, dict) or not set(RUNTIME_KEYS) <= set(runtime)
            or set(runtime) - set(RUNTIME_KEYS) - set(OPTIONAL_RUNTIME_KEYS)):
        raise ValueError(f"Bielik runtime block requires exactly {sorted(RUNTIME_KEYS)}")
    # Historical pilot configurations predate observation of n_ubatch. Keep
    # reading them without inventing that missing measurement retroactively.
    for key, value in runtime.items():
        kind = (RUNTIME_KEYS | OPTIONAL_RUNTIME_KEYS)[key]
        if isinstance(value, bool) or not isinstance(value, kind):
            raise ValueError(f"deployment.runtime.{key} must be {kind.__name__}")
        if kind is int and value <= 0:
            raise ValueError(f"deployment.runtime.{key} must be positive")
    if runtime["context_window"] <= ANSWER_TOKENS:
        raise ValueError("context_window must leave room for the answer as well as "
                         "the prompt; a window at or below the answer cap cannot")


def load_config(path: str | Path) -> dict[str, Any]:
    return validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
