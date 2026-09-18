# Weryfikacja alarmistycznych twierdzeń

Materiały do pracy magisterskiej Kamila Barana „Od werdyktów Demagoga do automatycznej weryfikacji: system weryfikacji alarmistycznych twierdzeń w mediach społecznościowych” (AGH, Wydział Humanistyczny, 2026).

`src/`, `tests/` — implementacja i testy; `config/`, `prompts/` — parametry i prompty badawcze; `docs/kodeks_kwalifikacji.md`, `data/eval/` — kwalifikacja i zbiory; `data/runs/`, `data/reports/` — dzienniki, oceny i wyniki; `data/index/eksport/manifest.json` — opis historycznego indeksu; `notebooks/` — trzy pliki obsługi Colaba wymagane przez testy.

## Środowisko

Python ≥3.12; instalacja wersji przypiętych w `uv.lock`:

```sh
uv sync --frozen --all-extras --group dev
cp .env.example .env
uv run --frozen pytest
```

Klucze uzupełnia się wyłącznie lokalnie. Testy: 712 zaliczonych, 10 pominiętych (niedołączone artefakty, brak FastAPI w użytym środowisku i istniejące wyłączenia). Historyczne przygotowanie zbioru wymaga niedołączonych danych pilotażowych i dziennika decyzji. Rysunek 3.2 wymaga dokumentu pracy; biblioteki rysunkowe są poza blokadą środowiska eksperymentu.

## Ponowna budowa korpusu i indeksu

Korpus i surowe pobrania nie są dołączone ze względu na rozmiar oraz prawa do treści źródłowych, w tym licencję CC BY-SA Wikipedii. Poniższe polecenia pobierają materiały, przetwarzają HTML i PDF-y GUS oraz budują indeks lokalny; wymagają sieci, miejsca na dane i urządzenia CUDA:

```sh
for etap in enumerate fetch parse dokumenty; do uv run --frozen python -m src.corpus.gov "$etap" --config config/gov.yaml; done
uv run --frozen python -m src.corpus.gus_pdf
uv run --frozen python -m src.corpus.wikipedia_dump
for etap in index select extract; do uv run --frozen python -m src.corpus.wikipedia "$etap"; done
uv run --frozen python -m src.corpus.fragmenty
uv run --frozen python -m src.index.buduj --urzadzenie cuda
uv run --frozen python -m src.corpus.fragmenty --pliki data/corpus/gus_pdf_documents.jsonl --wyjscie data/corpus/fragmenty_gus_pdf.jsonl
uv run --frozen python -m src.index.buduj --urzadzenie cuda --plik data/corpus/fragmenty_gus_pdf.jsonl --dolacz
uv run --frozen python -m src.index.eksport --katalog data/index/odtworzony
```

Uruchamiać w świeżym katalogu danych: nie dołączać tych samych PDF-ów drugi raz. Dla materiału referencyjnego Demagoga dostępny jest analogiczny moduł `src.corpus.demagog` z etapami `enumerate`, `fetch`, `parse` i konfiguracją `config/demagog.yaml`.

Porównanie z zachowanym manifestem (bez nadpisywania wzorca):

```sh
uv run --frozen python - <<'PY'
import json
from pathlib import Path
a, b = [json.loads(Path(f'data/index/{p}/manifest.json').read_text()) for p in ('eksport', 'odtworzony')]
keys = ('kolekcja', 'punktow', 'wymiar', 'typ', 'id_min', 'id_max', 'id_ciagle', 'suma_ladunkow_sha256', 'wektory_sha256')
assert all(a[k] == b[k] for k in keys), 'Indeks różni się od historycznego eksportu'
print('Zgodne parametry i obie sumy SHA-256')
PY
```

Sumy dotyczą treści ładunków i bajtów macierzy wektorów, nie plików GZIP/NPY. Nowe pobrania nie gwarantują historycznej identyczności: strony zmieniają się, moduł Wikipedii wybiera najnowszy zrzut (badanie: 2026-09-01), a wersje modeli i środowisko obliczeń wpływają na wektory. Niezgodność sum oznacza inny indeks.

## Znacznik i proweniencja

Tag `konfiguracja-testowa-v2` oznacza publiczną migawkę. Oryginalny manifest w `data/runs/freezes/konfiguracja-testowa-v2/` zachowuje historyczny commit `e7903d889a413b97a0692a5b0c7b67d901a153f2`; 89 plików konfiguracji i promptów zachowano bajtowo. Nowy commit i tag nie spełniają oryginalnego `verify_freeze`; nie dołączono także wskazanego tam pliku dowodów. Migawka dokumentuje wykonany eksperyment, bez ponownego zamrażania jego wyników.
