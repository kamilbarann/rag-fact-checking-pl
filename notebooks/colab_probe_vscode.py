"""Build the VS Code Colab notebook for the unchanged 5b.1 technical probe only.

    python -m notebooks.colab_probe_vscode

Transfer helpers are embedded in the notebook: the already released input ZIP
stays byte-for-byte unchanged and need not contain this new notebook.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from notebooks.colab_pipeline import CELLS

BUNDLE_NAME = "proba-c-colab-20260911.zip"
BUNDLE_SHA256 = "36dc88f0c0b61ca436e11c3ee9f4114ec1ce90da2967e897e4ff0df0a528284f"
EXPORT_SHA256 = {
    "manifest.json": "1752645607916d6a0944a78f9d4fbf2995fcdf03373a3e5d43af763e1b12e13c",
    "wektory.npy": "a157e829cdf82d3f96079ba6e97d6cdbf814ee8acd7e4d09ffeaaf57ba3e8bde",
    "ladunki.jsonl.gz": "6d45accdd278bd8589bf748fa3f8a7b09d9f32eba235b1e137adfc710f4662a5",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_bundle(path: Path, expected: str) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Brak {path}. W lokalnym Explorerze: Upload to Colab; poczekaj na koniec transferu.")
    if file_sha256(path) != expected:
        raise RuntimeError(f"Nieprawidlowa suma ZIP: {path.name}. Nie uruchamiaj kodu z tego pliku.")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("ZIP zawiera powtorzone sciezki")
        manifest = json.loads(archive.read("proba_c_bundle_manifest.json"))
        expected_names = set(manifest["input_sha256"]) | {"proba_c_bundle_manifest.json"}
        if set(names) != expected_names:
            raise RuntimeError("Zawartosc ZIP nie odpowiada manifestowi")
        for name in names:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ".git" in relative.parts:
                raise RuntimeError("Nieprawidlowa sciezka w ZIP")
        for name, checksum in manifest["input_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != checksum:
                raise RuntimeError(f"Bledna suma pliku w ZIP: {name}")
    return manifest


def stage_export(source: Path, destination: Path, checksums: dict) -> dict:
    # Verify all three uploads before making any importer input available.
    for name, checksum in checksums.items():
        path = source / name
        if not path.is_file() or file_sha256(path) != checksum:
            raise RuntimeError(f"Brak lub bledna suma {path}; zakoncz Upload to Colab przed importem.")
    destination.mkdir(parents=True, exist_ok=True)
    for name, checksum in checksums.items():
        target = destination / name
        if target.exists() and file_sha256(target) != checksum:
            raise RuntimeError(f"Inny eksport juz istnieje: {target}; nie nadpisano go.")
    for name in checksums:
        target = destination / name
        if not target.exists():
            shutil.copyfile(source / name, target)
    return {name: file_sha256(destination / name) for name in checksums}


def package_logs(content: Path, root: Path, destination: Path) -> dict:
    # Explicit allowlist: no .env, model weights, coding files or full corpus.
    candidates = [content / name for name in (
        "dziennik_srodowiska.json", "bielik.log", "qdrant.log", "proba_5b1_console.log")]
    run = root / "data/runs/proba-c-h3-cuda-20260910"
    if run.exists():
        candidates.extend(p for p in run.rglob("*") if p.is_file())
    files = {str(p.relative_to(content)): p for p in candidates if p.is_file()}
    report = {"purpose": "technical_pilot_C_only_not_formal_H3",
              "files_sha256": {name: file_sha256(p) for name, p in sorted(files.items())},
              "missing_top_level_logs": [str(p) for p in candidates[:4] if not p.exists()]}
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("logs_manifest.json", json.dumps(report, ensure_ascii=False, indent=2))
    return report


def build() -> dict:
    cells = []
    def add(kind, text):
        cell = {"cell_type": kind, "metadata": {}, "source": text.strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    def md(text): add("markdown", text)
    def code(text): add("code", text)
    def original(index): code(CELLS[index][1])

    md("""# Próba 5b.1 na L4 — Google Colab w VS Code

**Para wejściowa:** ten `colab_probe_vscode.ipynb` i niezmieniony
`proba-c-colab-20260911.zip`, SHA-256
`36dc88f0c0b61ca436e11c3ee9f4114ec1ce90da2967e897e4ff0df0a528284f`.
To próba 3 starych twierdzeń × 2 powtórzenia + rozgrzewka poza pomiarem.
Nie ma tu komórek uruchamiających test, kontrolę 50 zapytań ani formalny H3.

W VS Code otwórz ten notebook: **Select Kernel → Colab → New Colab Server → L4**.
Lokalny Python na Macu nie jest właściwym kernelem.
W lokalnym Explorerze dla każdego z czterech plików użyj **Upload to Colab**:
ZIP, `data/index/eksport/manifest.json`, `wektory.npy`, `ladunki.jsonl.gz`.
Przesyłamy pojedyncze pliki; mają leżeć bezpośrednio w `/content`.
Poczekaj na zakończenie wszystkich transferów, sprawdź je w **Colab → Contents**.
Notebook pozostaje otwarty lokalnie i wykonuje komórki na zdalnym kernelu.

Wykonuj bloki **1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12**.
Po błędzie zatrzymaj kolejne etapy i uruchom wyłącznie ostatni blok 12,
który pakuje także niepełne logi. Nie obniżaj progów, nie zmieniaj backendu.
Logi pobierz przez **Colab → Contents → odśwież → ZIP → Download**.
[Oficjalna instrukcja transferu](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#working-with-files).
""")
    md('## 1. Rzeczywista karta i środowisko')
    original(2)
    code('if "L4" not in srodowisko["karta"].get("name", ""):\n    raise SystemExit("Proba 5b.1 wymaga L4. Wybierz nowy serwer L4; nie zmieniaj required_gpu.")\n')
    md('## 2. Kontrola pakietu i kod próby\nNakładka służy tylko próbie C; jej manifest i rzeczywisty bazowy HEAD są zapisywane. Nie jest to zamrożony checkout.')
    helpers = "import hashlib, inspect, json, shutil, zipfile\nfrom pathlib import Path, PurePosixPath\n"
    helpers += f"BUNDLE_NAME = {BUNDLE_NAME!r}\nBUNDLE_SHA256 = {BUNDLE_SHA256!r}\nEXPORT_SHA256 = {EXPORT_SHA256!r}\n"
    helpers += "\n\n".join(inspect.getsource(f) for f in (file_sha256, verified_bundle, stage_export, package_logs))
    code(helpers)
    code(r"""
import os, subprocess
CONTENT = Path("/content")
ROOT = CONTENT / "proba-c-vscode"
BUNDLE = CONTENT / BUNDLE_NAME
bundle_manifest = verified_bundle(BUNDLE, BUNDLE_SHA256)
marker = ROOT / ".probe_bundle_sha256"
if ROOT.exists():
    if not marker.is_file() or marker.read_text().strip() != BUNDLE_SHA256:
        raise SystemExit(f"{ROOT} zawiera inny stan; uzyj nowego runtime. Nie nadpisano plikow.")
    # Reusing the same runtime must not silently restore changed inputs.
    for name, checksum in bundle_manifest["input_sha256"].items():
        if name == "config/wyszukiwanie.yaml":
            import yaml
            with zipfile.ZipFile(BUNDLE) as archive:
                expected_retrieval = yaml.safe_load(archive.read(name))
            actual_retrieval = yaml.safe_load((ROOT / name).read_text())
            if actual_retrieval.get("urzadzenie") == "cuda":
                expected_retrieval["urzadzenie"] = "cuda"
            if actual_retrieval != expected_retrieval:
                raise SystemExit("Parametry wyszukiwania zmienily sie poza wyborem CUDA.")
            continue
        if file_sha256(ROOT / name) != checksum:
            raise SystemExit(f"Plik pakietu zmienil sie: {name}. Zachowaj logi i wyjasnij roznice.")
else:
    subprocess.run(["git", "clone", "--depth", "50", "-b", "main",
                    "https://github.com/kamilbarann/rag-fact-checking-pl.git", str(ROOT)], check=True)
    with zipfile.ZipFile(BUNDLE) as archive:
        archive.extractall(ROOT)
    for name, checksum in bundle_manifest["input_sha256"].items():
        if file_sha256(ROOT / name) != checksum:
            raise SystemExit(f"Bledna suma po rozpakowaniu: {name}")
    marker.write_text(BUNDLE_SHA256 + "\n")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
srodowisko["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
srodowisko["pakiet"] = {"name": BUNDLE_NAME, "sha256": BUNDLE_SHA256,
                       "base_commit": bundle_manifest["base_commit"], "verified_files": len(bundle_manifest["input_sha256"]),
                       "purpose": bundle_manifest["purpose"], "working_tree_overlay": True}
srodowisko["repo_root"] = str(ROOT)
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
print("Zweryfikowany pakiet:", BUNDLE_NAME, "| katalog:", ROOT)
""")
    md('## 3. Zależności\nTe same wymagania minimalne co w pełnym notebooku; nie są dokładnymi wersjami z `uv.lock`. Zapisujemy faktycznie zainstalowane wersje, bez deklarowania ich z góry.')
    code(r"""
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
    "torch>=2.4", "transformers>=4.44", "FlagEmbedding>=1.3", "qdrant-client>=1.11",
    "pyyaml>=6.0", "python-dotenv>=1.0", "numpy>=2.0", "statsmodels>=0.14",
    "scipy>=1.11", "pypdf>=6.17", "google-genai>=0.3"], check=True)
""")
    md('## 4. Trzy pliki eksportu — sumy przed importem\nUpload trafia do `/content`. Importer `src.index.eksport.load` otrzyma jawnie katalog `/content/proba-c-vscode/data/index/eksport`, zawierający dokładnie nazwane trzy pliki. Nie przyjmuje pojedynczego ZIP ani samego `storage.sqlite`.')
    code(r"""
EKSPORT = ROOT / "data/index/eksport"
checked_export = stage_export(CONTENT, EKSPORT, EXPORT_SHA256)
srodowisko["eksport"] = {"directory": str(EKSPORT), "files_sha256": checked_export,
                         "manifest": json.loads((EKSPORT / "manifest.json").read_text())}
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
print("Eksport sprawdzony:", EKSPORT, "| punktow:", srodowisko["eksport"]["manifest"]["punktow"])
""")
    md('## 5. Qdrant 1.19.1 — serwer i gotowość')
    original(9)
    md('## 6. Import istniejących wektorów i oczekiwanie na HNSW\nTa komórka odtwarza kolekcję wyłącznie na serwerze próby. Nie uruchamiaj jej ponownie podczas pomiaru.')
    original(10)
    md('## 7. CUDA dla BGE — bez zmiany parametrów wyszukiwania')
    original(12)
    md('## 8. Gotowe koło llama-cpp-python 0.3.35 i sprawdzenie GPU\nZachowany instalator dobiera CUDA z `nvcc`, awaryjnie `nvidia-smi`, sprawdza glibc ≥ 2.35 i wymusza koło binarne. Muszą przejść `llama_supports_gpu_offload()` oraz importy FastAPI i serwera. Błąd kończy próbę; Ollama nie potwierdza 5b.1.')
    original(14)
    md('## 9. Te same wagi Bielika Q4_K_M')
    original(15)
    md('## 10. Serwer Bielika — /v1/models i /h3/capabilities\nZachowane endpointy, reset, konfiguracja runtime oraz kontrola wersji z pełnego notebooka.')
    original(17)
    md('## 11. Tylko próba 5b.1: 3 × 2 + rozgrzewka\nPomyślny import nie potwierdza CUDA. Dowodem są rzeczywiste logi tej próby, pełny offload wag, zerowe pominięcia tokenów i reset każdego żądania. Nie zmieniaj konfiguracji po alarmie. Ponowienie wznawia istniejący dziennik.')
    code(r"""
import importlib.metadata
srodowisko["wersje_zainstalowane"] = {dist.metadata["Name"]: dist.version
    for dist in importlib.metadata.distributions() if dist.metadata["Name"]}
DZIENNIK.write_text(json.dumps(srodowisko, ensure_ascii=False, indent=2), encoding="utf-8")
with (CONTENT / "proba_5b1_console.log").open("a", encoding="utf-8") as probe_log:
    process = subprocess.Popen([sys.executable, "-u", "-m", "src.experiments.h3_cuda_probe",
        "--config", "config/proba_c/h3_cuda.yaml"], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            probe_log.write(line)
            probe_log.flush()
        status = process.wait()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    if status:
        raise RuntimeError(f"Proba zakonczona bledem {status}; uruchom tylko pakowanie logow (12).")
""")
    md('## 12. Pakowanie logów do pobrania\nUruchom także po błędzie wcześniejszego bloku. W **Colab → Contents** odśwież widok, wybierz wygenerowany ZIP i **Download**. Przekaż cały ZIP, w tym dziennik środowiska, `bielik.log`, `qdrant.log`, konsolę oraz katalog próby (plan, dziennik, raport). Braki plików pozostają jawne.\n\n**Test końcowy i formalny H3 pozostają późniejszym etapem. Ten notebook ich nie uruchamia.**')
    code(r"""
import json, hashlib, zipfile
from pathlib import Path
from datetime import datetime, timezone
content = Path("/content")
root = content / "proba-c-vscode"
# This cell also works when setup stopped before transfer helpers were defined.
""" + "\n\n".join(inspect.getsource(f) for f in (file_sha256, package_logs)) + """
import hashlib, zipfile
output = content / ("proba-5b1-l4-logi-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".zip")
manifest = package_logs(content, root, output)
print("Do pobrania przez Colab > Contents > Download:", output)
print("SHA-256:", file_sha256(output))
print("Brakujace logi:", manifest["missing_top_level_logs"])
print("Test koncowy i formalny H3 pozostaja pozniejszym etapem.")
""")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "colab": {"name": "colab_probe_vscode.ipynb"}}, "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    Path("notebooks/colab_probe_vscode.ipynb").write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
