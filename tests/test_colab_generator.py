"""Exercise Colab preflight and failure paths without installing or loading models."""

import importlib.metadata
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from notebooks import colab_pipeline as notebook
from src.generation.config import load_config


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(notebook.platform, "system", lambda: "Linux")
    monkeypatch.setattr(notebook.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(notebook.platform, "libc_ver", lambda: ("glibc", "2.35"))


@pytest.mark.parametrize("version", ["2.35", "2.36", "2.100", "2.35.1"])
def test_supported_glibc_including_exact_boundary(linux, monkeypatch, version):
    monkeypatch.setattr(notebook.platform, "libc_ver", lambda: ("glibc", version))
    assert notebook.check_wheel_platform()["glibc"] == version


@pytest.mark.parametrize("libc", [("glibc", "2.34"), ("glibc", "2.9"),
                                  ("musl", "2.35"), ("", ""), ("glibc", "unknown")])
def test_incompatible_glibc_stops_before_any_install(linux, monkeypatch, libc):
    monkeypatch.setattr(notebook.platform, "libc_ver", lambda: libc)
    def forbidden(*args, **kwargs):
        pytest.fail("No command may run before platform validation passes")
    monkeypatch.setattr(notebook.subprocess, "run", forbidden)
    with pytest.raises(RuntimeError, match=r"glibc >= 2.35.*Ollamy"):
        notebook.install_cuda_wheel("llama-cpp-python==0.3.35")


@pytest.mark.parametrize("system,machine", [("Darwin", "x86_64"), ("Linux", "aarch64")])
def test_incompatible_wheel_platform(linux, monkeypatch, system, machine):
    monkeypatch.setattr(notebook.platform, "system", lambda: system)
    monkeypatch.setattr(notebook.platform, "machine", lambda: machine)
    with pytest.raises(RuntimeError, match="Linux x86_64"):
        notebook.check_wheel_platform()


def test_nvcc_takes_priority_over_driver(monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="Cuda compilation tools, release 12.8, V12.8.93")
    monkeypatch.setattr(notebook.subprocess, "run", run)
    assert notebook.detect_cuda() == {"version": "12.8", "source": "nvcc"}
    assert calls == [["nvcc", "--version"]]


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.CalledProcessError(1, "nvcc"),
                                     subprocess.TimeoutExpired("nvcc", 30), None])
def test_driver_fallback_on_unavailable_or_unparseable_nvcc(monkeypatch, failure):
    def run(command, **kwargs):
        if command[0] == "nvcc":
            if failure is not None:
                raise failure
            return SimpleNamespace(stdout="no version here")
        return SimpleNamespace(stdout="| NVIDIA-SMI 580.0 | CUDA Version: 13.0 |")
    monkeypatch.setattr(notebook.subprocess, "run", run)
    assert notebook.detect_cuda() == {"version": "13.0", "source": "nvidia-smi"}


def test_no_detectable_cuda_stops(monkeypatch):
    monkeypatch.setattr(notebook.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="unknown"))
    with pytest.raises(RuntimeError, match="nvcc ani nvidia-smi"):
        notebook.detect_cuda()


@pytest.mark.parametrize("cuda,index", [("12.1", "cu121"), ("12.2", "cu122"),
    ("12.3", "cu123"), ("12.4", "cu124"), ("12.5", "cu125"),
    ("12.6", "cu125"), ("12.7", "cu125"), ("12.8", "cu125"),
    ("12.9", "cu125"), ("13.0", "cu130")])
def test_cuda_wheel_routing(cuda, index):
    assert notebook.wheel_index(cuda) == index


@pytest.mark.parametrize("cuda", ["11.8", "12.0", "13.1", "14.0"])
def test_unapproved_cuda_never_crosses_major_version(cuda):
    with pytest.raises(RuntimeError, match="Ollamy"):
        notebook.wheel_index(cuda)


@pytest.fixture
def installer(linux, monkeypatch):
    monkeypatch.setattr(notebook, "detect_cuda", lambda: {"version": "12.9", "source": "nvcc"})
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=json.dumps({"version": "0.3.35", "gpu_offload": True, "server_imports": True}))
    monkeypatch.setattr(notebook.subprocess, "run", run)
    return calls


def test_installer_forces_selected_native_wheel_and_binary_extras(installer):
    result = notebook.install_cuda_wheel("llama-cpp-python==0.3.35")
    wheel, extras, probe = installer
    assert wheel[0] == extras[0] == probe[0] == sys.executable
    assert "--only-binary=:all:" in wheel and "--only-binary=:all:" in extras
    assert "--no-deps" in wheel and "--force-reinstall" in wheel
    assert "--no-cache-dir" in wheel
    assert wheel[wheel.index("--index-url") + 1].endswith("/cu125")
    assert "--extra-index-url" not in wheel
    assert wheel[-1] == "llama-cpp-python==0.3.35"
    assert extras[-1] == "llama-cpp-python[server]==0.3.35"
    assert probe[1:3] == ["-c", notebook.GPU_PROBE]
    assert result["gpu_offload"] is True
    assert result["cuda"] == {"version": "12.9", "source": "nvcc"}


def test_missing_wheel_stops_without_retrying_source(installer, monkeypatch):
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(notebook.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="Ollama.*Nie kompiluj"):
        notebook.install_cuda_wheel("llama-cpp-python==0.3.35")
    assert len(calls) == 1
    assert "--only-binary=:all:" in calls[0]


def test_wrong_configured_version_prevents_install(installer):
    with pytest.raises(RuntimeError, match="0.3.35"):
        notebook.install_cuda_wheel("llama-cpp-python==0.3.34")
    assert installer == []


def test_failed_gpu_probe_is_fatal_after_install(installer, monkeypatch):
    def run(command, **kwargs):
        if "-c" in command:
            raise subprocess.CalledProcessError(1, command, stderr="llama_supports_gpu_offload() = False")
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(notebook.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=r"gpu_offload\(\) = False.*\n.*Ollama"):
        notebook.install_cuda_wheel("llama-cpp-python==0.3.35")


def test_notebook_server_cell_cannot_skip_failed_gpu_check(monkeypatch):
    source = next(source for kind, source in notebook.CELLS
                  if kind == notebook.CODE and 'checked = srodowisko.get("llama_cpp"' in source)
    def forbidden(*args, **kwargs):
        pytest.fail("A failed or skipped GPU check must prevent Popen")
    monkeypatch.setattr(notebook.subprocess, "Popen", forbidden)
    with pytest.raises(SystemExit, match="kontrole GPU"):
        exec(source, {"srodowisko": {"llama_cpp": {"status": "blad", "gpu_offload": False}}})


@pytest.mark.parametrize("offload", [False, None, "missing"])
def test_probe_rejects_cpu_wheel_and_missing_function(monkeypatch, offload):
    library = SimpleNamespace(__version__="0.3.35")
    if offload != "missing":
        library.llama_supports_gpu_offload = lambda: offload
    monkeypatch.setitem(sys.modules, "llama_cpp", library)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.35")
    monkeypatch.setattr(sys, "argv", ["-c", "0.3.35"])
    with pytest.raises(RuntimeError, match="GPU"):
        exec(notebook.GPU_PROBE, {})


def test_probe_calls_gpu_function_and_checks_installed_version(monkeypatch, capsys):
    called = []
    def offload():
        called.append(True)
        return True
    library = SimpleNamespace(__version__="0.3.35", llama_supports_gpu_offload=offload)
    monkeypatch.setitem(sys.modules, "llama_cpp", library)
    monkeypatch.setitem(sys.modules, "fastapi", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "llama_cpp.server.app", SimpleNamespace())
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.35")
    monkeypatch.setattr(sys, "argv", ["-c", "0.3.35"])
    exec(notebook.GPU_PROBE, {})
    assert called == [True]
    probe = json.loads(capsys.readouterr().out)
    assert probe["gpu_offload"] is True and probe["server_imports"] is True
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.34")
    with pytest.raises(RuntimeError, match="nie zgadza"):
        exec(notebook.GPU_PROBE, {})


@pytest.mark.parametrize("missing", ["fastapi", "llama_cpp.server.app"])
def test_gpu_capable_wheel_without_server_dependencies_is_not_ready(monkeypatch, missing):
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        __version__="0.3.35", llama_supports_gpu_offload=lambda: True))
    monkeypatch.setitem(sys.modules, "fastapi", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "llama_cpp.server.app", SimpleNamespace())
    monkeypatch.setitem(sys.modules, missing, None)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.35")
    monkeypatch.setattr(sys, "argv", ["-c", "0.3.35"])
    with pytest.raises(RuntimeError, match="FastAPI.*Instalacja nie jest gotowa"):
        exec(notebook.GPU_PROBE, {})


def test_server_matches_current_configuration_and_preserves_path_spaces():
    profile = load_config("config/generation.yaml")["models"]["bielik"]
    command, url = notebook.server_command(profile, "/path with spaces/weights.gguf")
    assert command[:3] == [sys.executable, "-m", "src.experiments.h3_server"]
    assert command[command.index("--model") + 1] == "/path with spaces/weights.gguf"
    assert command[command.index("--model_alias") + 1] == profile["model"]
    for field, option in (("context_window", "--n_ctx"), ("batch_size", "--n_batch"),
                          ("gpu_layers", "--n_gpu_layers")):
        assert command[command.index(option) + 1] == str(profile["deployment"]["runtime"][field])
    assert command[command.index("--port") + 1] == "18080"
    assert url == "http://127.0.0.1:18080/v1/models"


def test_custom_local_endpoint_is_used_for_both_server_and_readiness():
    profile = load_config("config/generation.yaml")["models"]["bielik"]
    profile["endpoint"] = "http://localhost:8095/v1/chat/completions"
    command, url = notebook.server_command(profile, "weights")
    assert command[command.index("--host") + 1] == "localhost"
    assert command[-1] == "8095"
    assert url == "http://localhost:8095/v1/models"
    profile["endpoint"] = "https://example.org/v1/chat/completions"
    with pytest.raises(RuntimeError, match="lokalnego endpointu"):
        notebook.server_command(profile, "weights")


@pytest.fixture
def readiness(monkeypatch):
    now, calls, responses = [0.0], [], []
    monkeypatch.setattr(notebook.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(notebook.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))
    def open_url(url, timeout):
        calls.append(url)
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return io.StringIO(value)
    monkeypatch.setattr(notebook.urllib.request, "build_opener",
                        lambda *args: SimpleNamespace(open=open_url))
    return responses, calls, SimpleNamespace(poll=lambda: None)


def test_readiness_retries_http_errors_and_requires_expected_model(readiness):
    responses, calls, process = readiness
    responses.extend([OSError("connection refused"), "not JSON", '{"data":[{"id":"other"}]}',
                      '{"data":[{"id":"Bielik"}]}'])
    notebook.wait_for_models(process, "http://localhost:8080/v1/models", "Bielik", timeout=10)
    assert calls == ["http://localhost:8080/v1/models"] * 4


def test_readiness_timeout_and_dead_process_are_fatal(readiness):
    responses, calls, process = readiness
    responses.extend(['{"data":[]}', '{"data":[]}'])
    with pytest.raises(RuntimeError, match="po 4 s"):
        notebook.wait_for_models(process, "http://localhost/v1/models", "Bielik", timeout=4)
    dead = SimpleNamespace(poll=lambda: 1)
    with pytest.raises(RuntimeError, match="zakonczyl prace"):
        notebook.wait_for_models(dead, "http://localhost/v1/models", "Bielik")
    assert len(calls) == 2


def test_generated_notebook_matches_reviewed_source():
    assert json.loads(Path("notebooks/colab_pipeline.ipynb").read_text()) == notebook.build()
