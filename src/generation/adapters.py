"""Plain-text model APIs. No system messages, JSON mode, tools or SDK retries.

REST keeps the actual wire parameters visible and avoids SDKs silently changing
the supported parameter set. One POST is one attempt, logged by the caller.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Mapping, Protocol

import requests


class TransportError(RuntimeError):
    """No usable provider response, as distinct from invalid model-generated JSON."""

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None,
                 retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass(frozen=True)
class ModelReply:
    text: str
    raw_response: dict[str, Any]
    request_id: str | None = None


class ModelAdapter(Protocol):
    def request_body(self, messages: list[dict[str, str]]) -> dict[str, Any]: ...

    def send(self, body: dict[str, Any]) -> ModelReply: ...


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        if 0 <= seconds < float("inf"):
            return seconds
    except ValueError:
        pass
    try:
        return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


class HTTPAdapter:
    def __init__(self, model: Mapping[str, Any], generation: Mapping[str, Any],
                 timeout: float, *, session: Any = None,
                 environ: Mapping[str, str] | None = None) -> None:
        self.model, self.generation, self.timeout = dict(model), dict(generation), timeout
        self.session = session if session is not None else requests.Session()
        environ = os.environ if environ is None else environ
        key_name = model["api_key_env"]
        self.key = environ.get(key_name, "") if key_name else ""
        if key_name and not self.key.strip():
            raise ValueError(f"Missing API credential in {key_name}")

    def request_body(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        roles = [m.get("role") for m in messages]
        if roles not in (["user"], ["user", "assistant", "user"]):
            raise ValueError("Only an initial user turn or the controlled repair conversation is allowed")
        if any(set(m) != {"role", "content"} or not isinstance(m["content"], str) for m in messages):
            raise ValueError("Messages must contain only role and plain-text content")
        # Copy input: retry payloads must not change when a caller mutates its list.
        messages = [dict(m) for m in messages]
        settings, model = self.generation, self.model
        provider = model["provider"]
        if provider == "gemini":
            generation = {"temperature": settings["temperature"], "maxOutputTokens": settings["max_tokens"]}
            if model["seed_supported"]:
                generation["seed"] = settings["seed"]
            return {"contents": [{"role": "model" if m["role"] == "assistant" else "user",
                                  "parts": [{"text": m["content"]}]} for m in messages],
                    "generationConfig": generation}
        body = {"model": model["model"], "messages": messages,
                "temperature": settings["temperature"]}
        token_field = "max_completion_tokens" if provider == "openai" else "max_tokens"
        body[token_field] = settings["max_tokens"]
        if model["seed_supported"]:
            body["seed"] = settings["seed"]
        if provider == "openai":
            body["reasoning_effort"] = model.get("reasoning_effort", "none")
        return body

    def send(self, body: dict[str, Any]) -> ModelReply:
        headers = {"Content-Type": "application/json"}
        provider = self.model["provider"]
        if provider == "anthropic":
            headers.update({"x-api-key": self.key, "anthropic-version": self.model["api_version"]})
        elif provider == "gemini":
            headers["x-goog-api-key"] = self.key
        elif self.key:
            headers["Authorization"] = "Bearer " + self.key
        try:
            response = self.session.post(self.model["endpoint"], json=body, headers=headers,
                                         timeout=self.timeout, allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError) as exc:
            # Exception messages may contain credentials or provider payloads.
            raise TransportError(type(exc).__name__, retryable=True) from exc
        except requests.RequestException as exc:
            raise TransportError(type(exc).__name__, retryable=False) from exc
        if not 200 <= response.status_code < 300:
            status = response.status_code
            raise TransportError(f"HTTP {status}", status_code=status,
                                 retryable=status in {408, 409, 425, 429} or status >= 500,
                                 retry_after=_retry_after(response.headers.get("Retry-After")))
        try:
            raw = response.json()
            if not isinstance(raw, dict):
                raise ValueError("Response envelope must be an object")
            text = self._text(raw)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise TransportError("Invalid provider response envelope", retryable=True) from exc
        return ModelReply(text, raw, response.headers.get("x-request-id") or response.headers.get("request-id"))

    def _text(self, raw: dict[str, Any]) -> str:
        provider = self.model["provider"]
        if provider in {"openai", "bielik"}:
            message = raw["choices"][0]["message"]
            text = message.get("content")
            if text is None:
                text = message.get("refusal") or ""
        elif provider == "anthropic":
            text = "".join(b["text"] for b in raw["content"] if b["type"] == "text")
        else:
            candidates = raw.get("candidates", [])
            if not candidates and "promptFeedback" in raw:
                return ""  # Refusal/blocking is a model outcome, not an HTTP outage.
            text = "".join(p["text"] for p in candidates[0].get("content", {}).get("parts", [])
                           if "text" in p and not p.get("thought", False))
        if not isinstance(text, str):
            raise ValueError("Response text must be a string")
        return text


def create_adapter(config: dict[str, Any], **kwargs: Any) -> HTTPAdapter:
    return HTTPAdapter(config["models"][config["model_profile"]], config["generation"],
                       config["transport"]["timeout_seconds"], **kwargs)
