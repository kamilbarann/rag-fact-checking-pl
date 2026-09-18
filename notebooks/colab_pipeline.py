"""Source of `notebooks/colab_pipeline.ipynb`, kept as text so it reviews as code.

    python -m notebooks.colab_pipeline          # regenerates the .ipynb

A notebook stored only as JSON is unreadable in a diff and impossible to review
line by line, so the cells live here and the .ipynb is generated. Edit this file,
regenerate, commit both.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

OUT = Path("notebooks/colab_pipeline.ipynb")

MARKDOWN = "markdown"
CODE = "code"


def check_wheel_platform() -> dict:
    """Reject incompatible hosts before pip downloads or modifies anything."""
    system, machine = platform.system(), platform.machine()
    libc, version = platform.libc_ver()
    if system != "Linux" or machine != "x86_64":
        raise RuntimeError(f"Kolo wymaga Linux x86_64; wykryto {system} {machine}. Uzyj Ollamy.")
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*", version)
    if libc != "glibc" or not match or tuple(map(int, match.groups())) < (2, 35):
        raise RuntimeError(
            f"Kolo wymaga glibc >= 2.35; wykryto {libc or 'nieznana libc'} "
            f"{version or 'nieznana wersja'}. Instalacja przerwana. Uzyj Ollamy."
        )
    return {"system": system, "machine": machine, "glibc": version}


def detect_cuda() -> dict:
    """Prefer the toolkit version; record when only driver capability is known."""
    for command, pattern in (
        (["nvcc", "--version"], r"release\s+(\d+)\.(\d+)"),
        (["nvidia-smi"], r"CUDA Version:\s*(\d+)\.(\d+)"),
    ):
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        match = re.search(pattern, result.stdout)
        if match:
            return {"version": ".".join(match.groups()), "source": command[0]}
    raise RuntimeError("Nie udalo sie ustalic CUDA przez nvcc ani nvidia-smi. Uzyj Ollamy.")


def wheel_index(cuda_version: str) -> str:
    """Use only the approved CUDA families; never cross a major version."""
    version = tuple(map(int, cuda_version.split(".")))
    if version in {(12, minor) for minor in range(1, 6)} or version == (13, 0):
        return f"cu{version[0]}{version[1]}"
    if version in {(12, minor) for minor in range(6, 10)}:
        return "cu125"
    raise RuntimeError(f"Brak zatwierdzonego indeksu kol dla CUDA {cuda_version}. Uzyj Ollamy.")


# A fresh interpreter loads the installed native library, even after a notebook
# cell is rerun. importlib.reload cannot reliably replace an already loaded DLL.
GPU_PROBE = """
import importlib.metadata, json, sys
import llama_cpp
expected = sys.argv[1]
version = importlib.metadata.version('llama-cpp-python')
if version != expected or llama_cpp.__version__ != expected:
    raise RuntimeError(f'Wersja biblioteki {version} nie zgadza sie z {expected}')
if not callable(getattr(llama_cpp, 'llama_supports_gpu_offload', None)):
    raise RuntimeError('Brak llama_supports_gpu_offload(); nie mozna potwierdzic GPU')
offload = bool(llama_cpp.llama_supports_gpu_offload())
if not offload:
    raise RuntimeError('llama_supports_gpu_offload() = False; kolo bez obslugi GPU')
try:
    importlib.import_module('fastapi')
    importlib.import_module('llama_cpp.server.app')
except ImportError as error:
    raise RuntimeError('Brak dzialajacych zaleznosci serwera (FastAPI / llama_cpp.server.app). '
                       'Instalacja nie jest gotowa do 5b ani H3.') from error
print(json.dumps({'version': version, 'gpu_offload': offload, 'server_imports': True}))
"""


def install_cuda_wheel(server_version: str) -> dict:
    """Install the selected author's wheel and server extras, with no source path."""
    match = re.fullmatch(r"llama-cpp-python==(0\.3\.35)", server_version)
    if not match:
        raise RuntimeError("Konfiguracja musi wskazywac llama-cpp-python==0.3.35.")
    host = check_wheel_platform()
    cuda = detect_cuda()
    index = wheel_index(cuda["version"])
    version = match.group(1)
    index_url = f"https://abetlen.github.io/llama-cpp-python/whl/{index}"
    print(f"glibc {host['glibc']}; CUDA {cuda['version']} ({cuda['source']}) -> {index}", flush=True)
    pip = [sys.executable, "-m", "pip", "--isolated", "install", "--only-binary=:all:"]
    try:
        # Reinstall just the native package, so an existing CPU wheel cannot
        # satisfy the requirement. Only the selected author's index is searched.
        subprocess.run(pip + ["--no-deps", "--force-reinstall", "--no-cache-dir",
                              "--index-url", index_url, server_version], check=True)
        # Resolve extras separately: their wheels live on PyPI. The exact native
        # package is already installed; no source fallback is allowed here either.
        subprocess.run(pip + ["--index-url", "https://pypi.org/simple",
                              f"llama-cpp-python[server]=={version}"], check=True)
        result = subprocess.run([sys.executable, "-c", GPU_PROBE, version],
                                capture_output=True, text=True, check=True, timeout=60)
        probe = json.loads(result.stdout)
        if (probe.get("version") != version or probe.get("gpu_offload") is not True
                or probe.get("server_imports") is not True):
            raise ValueError("Nie potwierdzono wersji, obslugi GPU i zaleznosci serwera")
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise RuntimeError(
            f"Instalacja lub kontrola GPU nie powiodla sie: {detail}\n"
            "Przerwij te sciezke. Ollama (5c) sluzy tylko probie funkcjonalnej, nie H3. Nie kompiluj ze zrodel."
        ) from error
    return {**host, "cuda": cuda, "index": index, "index_url": index_url, **probe}


def server_command(profile: dict, weights: str) -> tuple[list[str], str]:
    """Use the configured endpoint, alias and runtime in the notebook interpreter."""
    endpoint = urlsplit(profile["endpoint"])
    if (endpoint.scheme != "http" or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}
            or endpoint.path != "/v1/chat/completions" or endpoint.query or endpoint.fragment
            or endpoint.username or endpoint.password):
        raise RuntimeError("Serwer Colaba wymaga lokalnego endpointu HTTP /v1/chat/completions.")
    runtime = profile["deployment"]["runtime"]
    command = [sys.executable, "-m", "src.experiments.h3_server", "--model", weights,
               "--model_alias", profile["model"],
               "--n_ctx", str(runtime["context_window"]),
               "--n_batch", str(runtime["batch_size"]),
               "--n_gpu_layers", str(runtime["gpu_layers"]),
               "--host", endpoint.hostname, "--port", str(endpoint.port or 80)]
    return command, endpoint._replace(path="/v1/models").geturl()


def wait_for_models(process, url: str, model: str, timeout: float = 300) -> None:
    """A running process or an unrelated HTTP 200 is not sufficient readiness."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    last_error = "brak odpowiedzi"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Serwer Bielika zakonczyl prace; sprawdz /content/bielik.log. Uzyj Ollamy.")
        try:
            with opener.open(url, timeout=min(5, max(0.01, deadline - time.monotonic()))) as response:
                payload = json.load(response)
            data = payload.get("data", []) if isinstance(payload, dict) else []
            if isinstance(data, list) and any(isinstance(row, dict) and row.get("id") == model for row in data):
                if process.poll() is None:
                    return
            last_error = f"/v1/models nie potwierdza modelu {model}"
        except (OSError, urllib.error.URLError, ValueError) as error:
            last_error = str(error)
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    raise RuntimeError(f"Serwer Bielika nie byl gotowy po {timeout:g} s: {last_error}. Uzyj Ollamy.")


CELLS: list[tuple[str, str]] = [

(MARKDOWN, """
# Pipeline weryfikacji twierdzeń — przebieg na Colabie

Notatnik uruchamia ten sam pipeline, co maszyna lokalna. **Różnić ma się wyłącznie
urządzenie.** Modele, ich wersje, prompty, parametry dekodowania i zawartość
indeksu są te same; zmienia się akcelerator i nic poza nim.

Powód przeniesienia: mediana czasu odpowiedzi na maszynie deweloperskiej
(Apple M4, 10 rdzeni GPU) wyniosła około 57 s wobec progu 10 s z hipotezy H3,
z czego samo generowanie 52 s. Metodologia wskazuje jako miarodajne dla H3
docelowe środowisko GPU o stałej konfiguracji, i tym środowiskiem jest ten
notatnik.

Kolejność komórek jest znacząca. Nie uruchamiaj ich wyrywkowo.
"""),

(MARKDOWN, """
## 1. Karta graficzna do dziennika

Pierwsza rzecz, jaka trafia do dziennika przebiegu. Colab przydziela różne karty
w zależności od dostępności, a wynik H3 jest wynikiem **dla konkretnej karty**;
przebieg bez zapisanego modelu karty jest nieporównywalny z żadnym innym i nie
da się go opisać w pracy.
"""),

(CODE, r"""
import json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

DZIENNIK = Path("/content/dziennik_srodowiska.json")

def karta() -> dict:
    # Model karty, pamiec i wersja sterownika, prosto z nvidia-smi.
    pola = ["name", "memory.total", "driver_version", "compute_cap"]
    try:
        surowe = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(pola)}", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as blad:
        # Brak karty nie jest sytuacja do obejscia: przebieg H3 bez GPU mierzylby
        # co innego niz to, co ma zmierzyc.
        return {"blad": f"{type(blad).__name__}: {blad}"}
    wartosci = [c.strip() for c in surowe.split("\n")[0].split(",")]
    return dict(zip(pola, wartosci))

srodowisko = {
    "czas_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "karta": karta(),
    "python": sys.version.split()[0],
    "platforma": platform.platform(),
}
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(srodowisko, ensure_ascii=False, indent=2))

if "blad" in srodowisko["karta"]:
    raise SystemExit(
        "Brak karty graficznej. Wybierz srodowisko z GPU: "
        "Runtime -> Change runtime type -> T4/L4/A100. "
        "Przebieg bez GPU nie jest przebiegiem H3."
    )
"""),

(MARKDOWN, """
## 2. Repozytorium i zależności

Kod jest ten sam, co lokalnie, wzięty z repozytorium po sha commita. Wersja jest
zapisywana do dziennika: przebieg, o którym nie wiadomo, jaki kod go wykonał,
nie jest odtwarzalny.
"""),

(CODE, r"""
REPO = "https://github.com/kamilbarann/rag-fact-checking-pl.git"
GALAZ = "main"

import os, subprocess
if not Path("/content/repo").exists():
    subprocess.run(["git", "clone", "--depth", "50", "-b", GALAZ, REPO, "/content/repo"], check=True)
os.chdir("/content/repo")

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                        text=True, check=True).stdout.strip()
srodowisko["commit"] = commit
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
print("commit:", commit)
"""),

(CODE, r"""
# Wersje przypiete tak, jak w pyproject.toml. Nie aktualizuj ich tutaj:
# inna wersja biblioteki to inna konfiguracja, a tabela 3.1 wymienia wersje.
!pip -q install "torch>=2.4" "transformers>=4.44" "FlagEmbedding>=1.3" \
    "qdrant-client>=1.11" "pyyaml>=6.0" "python-dotenv>=1.0" "numpy>=2.0" \
    "statsmodels>=0.14" "scipy>=1.11" "pypdf>=6.17" "google-genai>=0.3"
"""),

(MARKDOWN, """
## 3. Indeks: przeniesienie bez przeliczania

Kodowanie korpusu trwało godziny, więc **wektorów nie liczymy ponownie**. Jadą
gotowe, wyeksportowane lokalnie modułem `src.index.eksport`:

| Plik | Rozmiar | Co zawiera |
| --- | --- | --- |
| `wektory.npy` | 503 MB | float32, kształt (122 754, 1024), w kolejności identyfikatorów |
| `ladunki.jsonl.gz` | 26 MB | ładunki punktów, ta sama kolejność |
| `manifest.json` | < 1 KB | liczebności, zakres identyfikatorów, sumy kontrolne |

Razem **529 MB** zamiast 1,5 GB pliku `storage.sqlite`. Różnica bierze się stąd,
że plik lokalnego Qdranta ma narzut stron SQLite i kopie ładunków; sam materiał
to wektory i teksty.

**Nie przenosimy `storage.sqlite`.** Formatu lokalnego serwer Qdranta nie czyta,
a serwer jest tutaj potrzebny z osobnego powodu, opisanego niżej.

Wgraj zawartość `data/index/eksport/` do `/content/drive/MyDrive/rag-korpus-eksport/`
na Dysku Google, a potem zamontuj go poniżej.
Przy 529 MB i łączu 20 Mbit/s wysyłka zajmuje około 4 minuty, przy 100 Mbit/s
mniej niż minutę. Kopiowanie z Dysku na dysk lokalny Colaba to około minuta;
kopiujemy, bo czytanie pliku 503 MB przez montowany Dysk jest wolne i zawodne.
"""),

(CODE, r"""
from google.colab import drive
drive.mount("/content/drive")

# Sciezka na Dysku, do podmiany na wlasna.
ZRODLO = Path("/content/drive/MyDrive/rag-korpus-eksport")
EKSPORT = Path("/content/eksport")

assert ZRODLO.exists(), f"nie ma katalogu {ZRODLO}; wgraj tam data/index/eksport/"
EKSPORT.mkdir(exist_ok=True)
!cp -v {ZRODLO}/wektory.npy {ZRODLO}/ladunki.jsonl.gz {ZRODLO}/manifest.json {EKSPORT}/
print(json.loads((EKSPORT / "manifest.json").read_text(encoding="utf-8")))
"""),

(MARKDOWN, """
## 4. Serwer Qdranta zamiast trybu lokalnego

Lokalny Qdrant, którego używa maszyna deweloperska, **odpowiada na każde zapytanie
pełnym przeglądem kolekcji i ignoruje `SearchParams`**. Napisane jest to wprost
w kodzie biblioteki: `idf` jest jedynym polem, na które tryb lokalny reaguje.

Ma to dwie konsekwencje. Pierwsza: pomiar przybliżenia z punktu 11 wykonany
lokalnie porównywał wyszukiwanie dokładne z dokładnym i jego wynik 1,0000 był
tautologią. Powtórzony na serwerze z indeksem HNSW dał **średnie pokrycie 0,980,
minimum 0,800, 38 z 50 zapytań identycznych**, przy czym pierwsze trafienie nie
zmieniło się ani razu. Druga konsekwencja: pomiar H3 musi iść przez serwer, bo
inaczej mierzy czas pełnego przeglądu 122 754 wektorów, a nie czas indeksu HNSW,
który opisuje praca.

Cała ta ścieżka — serwer, wczytanie eksportu, budowa indeksu, pomiar — została
sprawdzona lokalnie przed przeniesieniem, żeby nie odkrywać jej wad na Colabie
przy naliczanych jednostkach.
"""),

(CODE, r"""
QDRANT_WERSJA = "v1.19.1"  # wersja sprawdzona lokalnie na tej samej sciezce
!wget -q https://github.com/qdrant/qdrant/releases/download/{QDRANT_WERSJA}/qdrant-x86_64-unknown-linux-gnu.tar.gz -O /content/qdrant.tar.gz
!tar -xzf /content/qdrant.tar.gz -C /content
!chmod +x /content/qdrant

import subprocess, time
serwer = subprocess.Popen(["/content/qdrant"], cwd="/content",
                          stdout=open("/content/qdrant.log", "w"),
                          stderr=subprocess.STDOUT)

from qdrant_client import QdrantClient
for _ in range(60):
    try:
        klient = QdrantClient(url="http://localhost:6333")
        klient.get_collections()
        break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit("serwer Qdranta nie wstal; zajrzyj do /content/qdrant.log")
print("serwer Qdranta odpowiada, wersja", QDRANT_WERSJA)
srodowisko["qdrant"] = QDRANT_WERSJA
"""),

(CODE, r"""
# Wgranie wyeksportowanej kolekcji. Sumy kontrolne z manifestu sa sprawdzane,
# wiec niepelna wysylka konczy sie bledem tutaj, a nie mniejszym indeksem,
# na ktorym policzylyby sie wszystkie pozniejsze metryki.
from src.index.eksport import load

from src.index.eksport import index_config

indeks = index_config()
punktow = load(klient, indeks["kolekcja"], EKSPORT, hnsw=indeks["hnsw"])
print("wgrano punktow:", punktow)
print("kolekcja liczy:", klient.count(indeks["kolekcja"], exact=True).count)

# Indeks HNSW buduje sie w tle. Status yellow znaczy, ze jeszcze trwa;
# pomiar na niedokonczonym indeksie opisywalby stan, ktory nikogo nie obsluguje.
import time
while True:
    info = klient.get_collection(indeks["kolekcja"])
    if str(info.status).endswith("green"):
        break
    print("  status:", info.status, "- czekam na zbudowanie indeksu", flush=True)
    time.sleep(15)
print("status:", info.status, "| hnsw:", info.config.hnsw_config)
srodowisko["hnsw"] = str(info.config.hnsw_config)
"""),

(MARKDOWN, """
## 5. Modele

Te same identyfikatory, co lokalnie. Zmienia się wyłącznie urządzenie:
`mps` na maszynie deweloperskiej, `cuda` tutaj.
"""),

(CODE, r"""
import torch
assert torch.cuda.is_available(), "brak CUDA mimo wykrytej karty"
URZADZENIE = "cuda"
print(torch.cuda.get_device_name(0), "|", torch.__version__)

import yaml
for plik, klucz in (("config/wyszukiwanie.yaml", "urzadzenie"),):
    konfiguracja = yaml.safe_load(Path(plik).read_text(encoding="utf-8"))
    konfiguracja[klucz] = URZADZENIE
    Path(plik).write_text(yaml.safe_dump(konfiguracja, allow_unicode=True), encoding="utf-8")
    print(f"{plik}: {klucz} -> {URZADZENIE}")
"""),

(MARKDOWN, """
### 5a. llama-cpp-python: gotowe koło, nie budowanie ze źródeł

Wersja przypięta do **0.3.35**. Na PyPI jest dla niej **wyłącznie archiwum
źródłowe**, więc zwykłe `pip install llama-cpp-python==0.3.35` **kompiluje CUDA
ze źródeł** i trwa to kilkanaście do kilkudziesięciu minut, bo nvcc buduje jądra
dla wszystkich architektur naraz. Tego nie robimy na naliczanych jednostkach.

Gotowe koła stoją w osobnym indeksie autora. Sprawdzone przed przeniesieniem:

| Indeks | Koło 0.3.35 na Linuksa | Rozmiar |
| --- | --- | --- |
| `cu121`, `cu122`, `cu123`, `cu124`, `cu125` | jest | ~1,6 GB |
| `cu126`, `cu127`, `cu128`, `cu129` | **indeksu nie ma wcale** | — |
| `cu130` | jest | 726 MB |

Koło ma znacznik `py3-none-manylinux_2_35_x86_64`, czyli **nie zależy od wersji
Pythona** — odpada cała klasa ryzyka związana z tym, co Colab akurat ma. Wymaga
za to Linuksa x86_64 i glibc co najmniej 2.35, co Ubuntu 22.04 spełnia dokładnie.

Komórka niżej wykrywa wersję CUDA i dobiera indeks sama. Gdy trafi na 12.6–12.9,
dla których indeksu nie ma, schodzi do `cu125`: wydania CUDA 12.x są zgodne
w obrębie wersji głównej, więc koło zbudowane pod 12.5 działa na nowszym
sterowniku z tej samej rodziny. Źródło wykrytej wersji jest zapisywane:
`nvcc` podaje wersję zestawu narzędzi, a awaryjny `nvidia-smi` możliwości sterownika.

Przed pobieraniem koła sprawdzane są Linux x86_64 i **glibc ≥ 2.35**.
Instalator używa `--only-binary=:all:`: brak zgodnego koła przerywa komórkę.
`--prefer-binary` nie zapewniałoby tego, ponieważ dopuszcza archiwum źródłowe.
Po instalacji osobny proces Pythona sprawdza wersję i obowiązkowo wywołuje
`llama_supports_gpu_offload()` oraz importy FastAPI i `llama_cpp.server.app`.
Fałsz, brak funkcji, zależności serwera lub błąd ładowania biblioteki przerywa
tę ścieżkę. Ollama z 5c pozwala sprawdzić przepływ funkcjonalny; nie potwierdza H3.
"""),

(CODE, r"""
from src.generation.config import load_config as load_generation
from notebooks.colab_pipeline import install_cuda_wheel

generacja = load_generation("config/generation.yaml")
deployment = generacja["models"]["bielik"]["deployment"]
# Invalidate an earlier successful cell before attempting a new installation.
srodowisko["llama_cpp"] = {"status": "instalowanie", "wymagana_wersja": deployment["server_version"]}
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
try:
    srodowisko["llama_cpp"] = {**install_cuda_wheel(deployment["server_version"]), "status": "gotowy"}
except RuntimeError as error:
    srodowisko["llama_cpp"].update(status="blad", blad=str(error))
    raise SystemExit(str(error)) from error
finally:
    DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(srodowisko["llama_cpp"], ensure_ascii=False, indent=2))
"""),

(CODE, r"""
from huggingface_hub import hf_hub_download
WAGI = hf_hub_download(
    "speakleash/Bielik-11B-v3.0-Instruct-GGUF",
    "Bielik-11B-v3.0-Instruct.Q4_K_M.gguf",
)
print("wagi:", WAGI)
"""),

(MARKDOWN, """
### 5b. Bielik jako serwer HTTP, nie obiekt w pamięci

Warstwa sterująca rozmawia z generatorem **po HTTP**, pod adresem z
`config/generation.yaml` (`http://127.0.0.1:8080/v1/chat/completions`). Model
wczytany jako obiekt `Llama` w pamięci notatnika nie zostałby przez nią użyty
w ogóle. Startuje tu aplikacja `llama_cpp.server` przez moduł
`src.experiments.h3_server`, z interfejsem Chat Completions pod tym adresem.
Dodatkowa ścieżka `/h3/v1/chat/completions` czyści kontekst przed każdym żądaniem
i mierzy przetwarzanie całego promptu. Używa jej wyłącznie aparatura H3;
zwykłe przebiegi nadal korzystają ze ścieżki `/v1` z konfiguracji.

Okno kontekstu, rozmiar partii i liczba warstw na GPU są brane z manifestu
wdrożenia. Start wymaga udanej kontroli GPU z 5a. Gotowość oznacza odpowiedź
`/v1/models` z identyfikatorem modelu zgodnym z konfiguracją, w ciągu 300 sekund.
Następnie `/h3/capabilities` musi potwierdzić politykę czyszczenia kontekstu,
wersję, sumę kontrolną kodu pomiarowego i obsługę GPU.
"""),

(CODE, r"""
from src.generation.config import load_config as load_generation
from notebooks.colab_pipeline import server_command, wait_for_models
from src.experiments.h3_cache import CacheControlError, check_server

generacja = load_generation("config/generation.yaml")
profile = generacja["models"]["bielik"]
checked = srodowisko.get("llama_cpp", {})
if (checked.get("status") != "gotowy" or checked.get("gpu_offload") is not True
        or checked.get("server_imports") is not True
        or profile["deployment"]["server_version"] != f"llama-cpp-python=={checked.get('version')}"):
    raise SystemExit("Najpierw zakoncz pomyslnie instalacje i kontrole GPU w 5a.")

import shlex, socket, subprocess
from urllib.parse import urlsplit
polecenie, models_url = server_command(profile, WAGI)
address = urlsplit(models_url)
# Do not mistake a previous process's /v1/models for this server's readiness.
try:
    with socket.create_connection((address.hostname, address.port or 80), timeout=1):
        raise SystemExit("Port Bielika jest juz zajety. Zatrzymaj poprzedni serwer przed ponowieniem 5b.")
except OSError:
    pass
print(shlex.join(polecenie))
with open("/content/bielik.log", "w") as log:
    bielik = subprocess.Popen(polecenie, stdout=log, stderr=subprocess.STDOUT)
try:
    wait_for_models(bielik, models_url, profile["model"])
    h3_capabilities = check_server(profile["endpoint"])
except (RuntimeError, CacheControlError) as error:
    if bielik.poll() is None:
        bielik.terminate()
        try:
            bielik.wait(timeout=10)
        except subprocess.TimeoutExpired:
            bielik.kill()
            bielik.wait()
    srodowisko["bielik_serwer"] = {"status": "blad", "blad": str(error)}
    DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(str(error)) from error

print("serwer Bielika potwierdzil model:", profile["model"], "pod", models_url)
srodowisko["bielik_serwer"] = {"status": "gotowy", "polecenie": polecenie, "models_url": models_url,
                              "h3_capabilities": h3_capabilities}
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
"""),

(MARKDOWN, """
### 5b.1. Próba techniczna C: reset i telemetria na L4

Uruchom po udanej komórce **5b** i uruchomieniu Qdranta z istniejącą kolekcją
(sekcja 4). Wymaga aktualnych plików repozytorium oraz trzech starych twierdzeń
z `data/runs/proba-c-20260910/twierdzenia.jsonl` i plików `probka_30.csv`,
`klucz_30.csv` w `data/pilot/`. Nie używa nowych 900 ani powtórki 30.

To osobny tryb: **3 × 2 + jedna rozgrzewka**, bez zamrożenia i bez wnioskowania
H3. Sprawdza tę samą trasę resetu oraz telemetrię co formalna aparatura.
Brak pełnego przeliczenia promptu lub resetu przerywa próbę. Trzy twierdzenia
nie zapewniają mocy kontroli spadku mediany; zerowa liczba pominiętych tokenów
jest sprawdzana w każdym żądaniu. Zapis zachowuje surowe odpowiedzi i czasy.
Powtórzenie tego polecenia wznawia dziennik, bez ponawiania zamkniętych pomiarów.

**Na potrzeby próby C nie uruchamiaj sekcji 6 (50 zapytań), 7 (formalny H3)
ani 8 (test).** Zabierz cały katalog `data/runs/proba-c-h3-cuda-20260910/`.
"""),

(CODE, r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "src.experiments.h3_cuda_probe",
                "--config", "config/proba_c/h3_cuda.yaml"], check=True)
"""),

(MARKDOWN, """
### 5c. Wariant zapasowy: Ollama

Uruchamiać **tylko wtedy**, gdy środowisko nie spełnia wymagań koła, instalacja
lub kontrola GPU z 5a zawiodła albo serwer z 5b nie wstaje.
Nie kompiluj llama-cpp-python ze źródeł na naliczanych
jednostkach: budowanie jąder CUDA zajmuje kilkanaście do kilkudziesięciu minut,
bo domyślnie idzie dla wszystkich architektur naraz.

Ta ścieżka jest **sprawdzona**: przebieg kontrolny od końca do końca, dziesięć
twierdzeń, przeszedł na niej lokalnie w całości. Ollama wystawia ten sam
interfejs zgodny z Chat Completions. W konfiguracji trzeba zmienić endpoint,
nazwę modelu oraz **`deployment.server_version` na rzeczywistą wersję Ollamy**
z `/api/version`. Nie wolno zostawić w metadanych `llama-cpp-python==0.3.35`.
Okno kontekstu trzeba zapisać w modelu pochodnym, bo punkt końcowy zgodny
z OpenAI nie przyjmuje `num_ctx` w treści żądania.

Jeżeli 5a przerwała wykonanie, uruchom osobną komórkę pobrania wag przed 5c.
Ten wariant uruchamiasz ręcznie, po sprawdzeniu przyczyny błędu; notatnik nie
zmienia automatycznie backendu podczas pomiaru.

Ollama pozostaje wariantem awaryjnym dla przebiegów funkcjonalnych.
**Formalny H3 zatrzyma się na Ollamie**: ignoruje ona `cache_prompt=false`
i nie dostarcza wymaganej kontroli kontekstu ani telemetrii przetwarzania promptu.
"""),

(CODE, r"""
# WARIANT ZAPASOWY. Odkomentuj tylko, gdy 5a albo 5b zawiodly.
#
# !curl -fsSL https://ollama.com/install.sh | sh
# ollama_proc = subprocess.Popen(["ollama", "serve"],
#                                stdout=open("/content/ollama.log", "w"),
#                                stderr=subprocess.STDOUT)
# import time, urllib.request, yaml
# opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# for _ in range(60):
#     try:
#         with opener.open("http://127.0.0.1:11434/api/version", timeout=2) as response:
#             ollama_version = json.load(response)["version"]
#         break
#     except OSError:
#         time.sleep(1)
# else:
#     raise SystemExit("Ollama nie wstala; sprawdz /content/ollama.log")
# generacja = load_generation("config/generation.yaml")
# profile = generacja["models"]["bielik"]
# runtime = profile["deployment"]["runtime"]
# Path("/content/Modelfile").write_text(
#     f'FROM {json.dumps(str(WAGI))}\n'
#     f'PARAMETER num_ctx {runtime["context_window"]}\n'
#     f'PARAMETER num_batch {runtime["batch_size"]}\n'
#     f'PARAMETER num_gpu {runtime["gpu_layers"]}\n'
#     'PARAMETER temperature 0\n', encoding="utf-8")
# subprocess.run(["ollama", "create", "bielik-v3-q4k-ctx8192", "-f", "/content/Modelfile"], check=True)
# profile["endpoint"] = "http://127.0.0.1:11434/v1/chat/completions"
# profile["model"] = "bielik-v3-q4k-ctx8192"
# profile["deployment"]["server_version"] = f"ollama=={ollama_version}"
# Path("config/generation.yaml").write_text(yaml.safe_dump(generacja, allow_unicode=True), encoding="utf-8")
# from notebooks.colab_pipeline import wait_for_models
# wait_for_models(ollama_proc, "http://127.0.0.1:11434/v1/models", profile["model"] + ":latest")
# srodowisko["bielik_serwer"] = {"backend": "ollama", "version": ollama_version,
#                               "endpoint": profile["endpoint"], "model": profile["model"]}
# DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
# #
# # Before any H3 measurement, confirm full GPU residency with `ollama ps`.
# # Commit the changed backend configuration before freezing; do not freeze here.
"""),

(MARKDOWN, """
## 6. Pomiar przybliżenia, teraz na prawdziwym indeksie

To, czego nie dało się zmierzyć lokalnie. Serwer Qdranta buduje indeks HNSW,
więc porównanie z `SearchParams(exact=True)` mierzy wreszcie różnicę między
przybliżeniem a pełnym przeglądem.
"""),

(CODE, r"""
!python -m src.index.kontrola --kolekcja korpus --zapytan 50 --urzadzenie cuda
"""),

(MARKDOWN, """
## 7. H3: czas odpowiedzi na tej karcie

Dedykowany eksperyment z `src/experiments/h3.py`: 40 twierdzeń, pięć powtórzeń,
z rozbiciem na kodowanie, wyszukiwanie, reranking i generowanie, z przedziałami
bootstrap. Wymaga zamrożonej konfiguracji.

Punkt odniesienia z maszyny deweloperskiej: mediana 57 s, z czego generowanie
52 s, reranking 4,87 s, kodowanie z wyszukiwaniem 0,27 s.
"""),

(CODE, r"""
!python -m src.experiments.h3 --config config/h3.yaml
"""),

(MARKDOWN, """
## 8. Przebieg testowy

Cztery konfiguracje B-RAG/B-LLM/G-RAG/G-LLM. Uruchamiać dopiero po zamrożeniu konfiguracji
i po obejrzeniu wyniku H3.

**Na części testowej nie liczy się żadnej metryki przed zamrożeniem.**
`src/evaluation/metryki.py` odmawia pracy na części testowej, dopóki
`konfiguracja_zamrozona` nie jest ustawione, i tej blokady nie omijamy tutaj.
"""),

(CODE, r"""
# Odkomentuj po zamrozeniu konfiguracji.
# !python -m src.pipeline.przebieg --config config/przebieg_testowy.yaml
"""),

(CODE, r"""
# Dziennik srodowiska do zabrania z powrotem. Model karty jest jego czescia
# obowiazkowa: bez niego wynik H3 nie jest opisywalny.
print(DZIENNIK.read_text(encoding="utf-8"))
!cp {DZIENNIK} {ZRODLO}/dziennik_srodowiska_$(date +%Y%m%d_%H%M%S).json
"""),
]


def build() -> dict:
    cells = []
    for kind, source in CELLS:
        lines = source.strip("\n").splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == CODE:
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {OUT}, komorek: {len(CELLS)}")
