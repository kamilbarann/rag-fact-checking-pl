"""Cold context, synchronized prefill boundaries and isolated HTTP routes."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from src.experiments import h3_server


class Model:
    def __init__(self):
        self.n_tokens = 100
        self.cache = object()
        self.events = []
        self.now = 0
        self._ctx = SimpleNamespace(kv_cache_clear=lambda: self.events.append("native_clear"))
        self.ctx = object()

    def reset(self):
        self.events.append("reset")
        self.n_tokens = 0

    def set_cache(self, value):
        self.events.append("saved_cache_off")
        self.cache = value

    def sync(self):
        self.now += .002  # Pending GPU work must be included in prefill time.
        self.events.append("sync")

    def eval(self, tokens):
        self.events.append(("eval", len(tokens)))
        self.n_tokens += len(tokens)
        self.now += .1

    def create_chat_completion(self, **kwargs):
        assert self.cache is None and self.n_tokens == 0
        assert self.events[-1] == "sync"
        self.eval([1] * 513)  # Full prompt, including a 1-token final batch.
        self.eval([2])  # Decoding must not enter the prefill timing or count.
        return {"choices": [{"message": {"content": "answer"}}], "usage": {"prompt_tokens": 513}}


def test_every_request_clears_both_caches_before_prefill_and_excludes_decoding():
    model = Model()
    for _ in range(3):  # Same prompt, including a repair, receives the same reset.
        result = h3_server.measured_completion(model, {}, synchronize=model.sync, clock=lambda: model.now)
        data = result["h3_prompt"]
        assert data["context_reset"] is True
        assert data["prompt_tokens_evaluated"] == 513
        assert data["cached_prompt_tokens"] == 0
        assert data["prompt_eval_ms"] == pytest.approx(102)
        assert "eval" not in vars(model)  # Class method restored after instrumentation.
        assert model.events[:4] == ["saved_cache_off", "reset", "native_clear", "sync"]
        model.events.clear()


def test_eval_is_restored_even_when_generation_fails():
    model = Model()
    def fail(**kwargs):
        model.eval([1, 2])
        raise RuntimeError("generation failed")
    model.create_chat_completion = fail
    original = lambda tokens: None
    model.eval = original
    with pytest.raises(RuntimeError, match="generation failed"):
        h3_server.measured_completion(model, {}, synchronize=model.sync, clock=lambda: model.now)
    assert model.eval is original


def test_skipped_prefill_does_not_fabricate_a_timing():
    model = Model()
    model.create_chat_completion = lambda **kw: {"usage": {"prompt_tokens": 100}}
    with pytest.raises(RuntimeError, match="No prompt evaluation"):
        h3_server.measured_completion(model, {}, synchronize=model.sync)
    assert "eval" not in vars(model)


def test_partial_prompt_evaluation_is_visible_to_the_client():
    model = Model()
    def partial(**kwargs):
        model.eval([1])
        return {"usage": {"prompt_tokens": 513}}
    model.create_chat_completion = partial
    result = h3_server.measured_completion(model, {}, synchronize=model.sync, clock=lambda: model.now)
    assert result["h3_prompt"]["prompt_tokens_evaluated"] == 1
    assert result["h3_prompt"]["cached_prompt_tokens"] == 512


def test_version_pin_prevents_starting_against_a_different_internal_api(monkeypatch):
    monkeypatch.setattr(h3_server.importlib.metadata, "version", lambda _: "0.3.34")
    with pytest.raises(SystemExit, match="0.3.35"):
        h3_server.main()


def test_http_routes_preserve_diagnostics_and_share_the_upstream_model_lock(monkeypatch):
    # Optional server dependency: exercised when installed, including Colab.
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from pydantic import BaseModel

    class Body(BaseModel):
        model: str
        messages: list[dict]
        stream: bool = False

    model = Model()
    lock = asyncio.Lock()
    proxy = object()

    async def get_proxy():
        async with lock:
            yield proxy

    def prepare(body, received_proxy, name, kwargs):
        assert lock.locked() and received_proxy is proxy and name == "Bielik"
        return model

    completion = model.create_chat_completion
    def locked_completion(**kwargs):
        assert lock.locked()
        return completion(**kwargs)
    model.create_chat_completion = locked_completion
    upstream = SimpleNamespace(get_llama_proxy=get_proxy, prepare_request_resources=prepare)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        llama_supports_gpu_offload=lambda: True, llama_synchronize=lambda ctx: model.sync()))
    monkeypatch.setitem(sys.modules, "llama_cpp.server", SimpleNamespace(app=upstream))
    monkeypatch.setitem(sys.modules, "llama_cpp.server.types", SimpleNamespace(CreateChatCompletionRequest=Body))
    app = fastapi.FastAPI()
    app.add_api_route("/v1/models", lambda: {"data": [{"id": "Bielik"}]})
    app.add_api_route("/v1/chat/completions", lambda: {"ordinary": True}, methods=["POST"])
    h3_server.add_measurement_routes(app)
    with TestClient(app) as client:
        assert client.get("/v1/models").json() == {"data": [{"id": "Bielik"}]}
        assert client.post("/v1/chat/completions").json() == {"ordinary": True}
        assert not model.events
        assert client.get(h3_server.CAPABILITIES_PATH).json()["gpu_offload"] is True
        body = {"model": "Bielik", "messages": [{"role": "user", "content": "claim"}]}
        for _ in range(2):
            response = client.post(h3_server.MEASUREMENT_PATH, json=body)
            assert response.status_code == 200
            assert response.json()["h3_prompt"]["prompt_tokens_evaluated"] == 513
            assert not lock.locked()
        for forbidden in ({"stream": True}, {"response_format": {"type": "json_object"}},
                          {"messages": [{"role": "system", "content": "claim"}]}):
            assert client.post(h3_server.MEASUREMENT_PATH, json=body | forbidden).status_code == 400
