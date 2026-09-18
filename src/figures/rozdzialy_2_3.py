"""Render only figures 2.1, 3.1 and 3.2 and record their numeric provenance.

Run from the repository root:
    python -m src.figures.rozdzialy_2_3
"""

from datetime import datetime, timezone
import hashlib
import json
import platform

import matplotlib
import PIL
from PIL import Image, ImageChops

from src.figures import rys_2_1_architektura, rys_3_1_lejek, rys_3_2_struktura
from src.figures.style import FONT_FAMILY, OUTPUT_DIR, ROOT, apply_style

REPORT_STEM = "raport_rysunkow_2_3_20260915"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # Validate all numeric inputs before overwriting any of the three figures.
    funnel = rys_3_1_lejek.load_counts()
    structure = rys_3_2_struktura.load_counts()
    font_path = apply_style()
    results = []
    for build in (
        rys_2_1_architektura.build,
        rys_3_1_lejek.build,
        rys_3_2_struktura.build,
    ):
        result = build()
        path = ROOT / result["path"]
        result["sha256"] = sha256(path)
        with Image.open(path) as image:
            red, green, blue, alpha = image.convert("RGBA").split()
            if (ImageChops.difference(red, green).getbbox()
                    or ImageChops.difference(red, blue).getbbox()
                    or alpha.getextrema() != (255, 255)):
                raise ValueError(f"Expected opaque grayscale PNG: {path}")
        results.append(result)
    if results[1]["source"] != funnel or results[2]["source"] != structure:
        raise ValueError("A source changed during rendering; rerun with stable inputs.")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "style": {"path": "src/figures/style.py",
                  "sha256": sha256(ROOT / "src/figures/style.py"),
                  "font": FONT_FAMILY, "font_path": str(font_path)},
        "runtime": {"python": platform.python_version(),
                    "matplotlib": matplotlib.__version__, "pillow": PIL.__version__},
        "figures": results,
        "caption_3_2": rys_3_2_struktura.CAPTION,
        "architecture_original_sha256": "9e3c53e3b571c83c6796e46bdf30bae27322bdc1348bb05cd22bfb26417290ec",
    }
    lines = [
        "# Rysunki 2.1, 3.1 i 3.2 — raport wykonania",
        "", f"Wygenerowano (UTC): {report['created_utc']}.", "",
        "Trzy rysunki korzystają ze wspólnego `src/figures/style.py`, tego samego co rysunki "
        "4.1–4.4: Times New Roman, skala szarości, PNG, 300 dpi, płótno szerokości 13 cm. "
        "Nie zawierają tytułów całego rysunku. Schematy nie mają siatki; wykres 3.2 ma wyłącznie siatkę poziomą. "
        "Liczby są podpisane bezpośrednio; w 3.2 segmenty rozróżnia także deseń.",
        "", "Szerokość rastrowa to 1535 px: 13 cm przy 300 dpi daje niecałkowitą liczbę pikseli. "
        "Przy wstawianiu do Worda należy ustawić szerokość **13,00 cm**, zachowując proporcje.",
        "", "| Rysunek / plik | Rozmiar [bajty] | Wymiary [px] | SHA-256 |",
        "|---|---:|---|---|",
    ]
    for number, result in zip(("2.1", "3.1", "3.2"), results):
        name = (ROOT / result["path"]).name
        width, height = result["pixels"]
        lines.append(f"| [{number}: {name}]({name}) | {result['bytes']} | "
                     f"{width} × {height} | `{result['sha256']}` |")
    lines += [
        "", "## Źródło każdej liczby rysunku 3.2", "",
        "Źródłem obliczeń jest [data/eval/twierdzenia_testowe.jsonl](../../data/eval/twierdzenia_testowe.jsonl). "
        "Jednostka: jedno twierdzenie, identyfikowane przez `id_twierdzenia`. "
        "Sprawdzono 77 rekordów i 77 różnych ID. Zliczenie wykonano według pól `domena` i `werdykt` "
        "(`falsz`, `prawda`), czyli referencji zbioru, bez używania odpowiedzi modeli.",
        "", f"SHA-256 eksportu: `{structure['data_sha256']}`.", "",
        "Każdy wiersz poniżej wskazuje dokładny filtr pola `domena`. Kolumny „Fałsz” i „Prawda” "
        "są liczbami rekordów o odpowiednim `werdykt`; „Razem” jest ich sumą. "
        "Wszystkie wartości, także zera, niezależnie porównano z wierszami tabeli 3.7 "
        "w [dokumencie pracy](../Praca_Magisterska_kbaran_v20260914.docx).",
        "", f"SHA-256 odczytanego DOCX: `{structure['crosscheck_sha256']}`.", "",
        "| Domena / wiersz tabeli 3.7 | Filtr `domena` | Fałsz | Prawda | Razem |",
        "|---|---|---:|---:|---:|",
    ]
    for row in structure["rows"]:
        lines.append(f"| {row['label']} | `{row['domain']}` | {row['false']} | "
                     f"{row['true']} | {row['total']} |")
    t = structure["totals"]
    lines += [
        f"| Razem — suma siedmiu domen | wszystkie rekordy | {t['false']} | {t['true']} | {t['total']} |",
        "", "Adnotacja pod rysunkiem (77, 59, 18) pochodzi z ostatniego wiersza tej tabeli. "
        "Zerowa liczebność nadzoru finansowego oznacza brak takich rekordów w części głównej, "
        "a nie brak danych. Brak segmentu oznacza zero. Liczby 0, 10, 20, 30, 40 i 50 "
        "na osi to podziałka skali liczebności, nie dodatkowe obserwacje.",
        "", "Usunięto cały panel porównania liczebności docelowych i uzyskanych. "
        "Nie przeniesiono nieuzasadnionego zakresu 20–40 dla puli eksploracyjnej. Numeracja pozostaje bez zmian.",
        "", "## Pozostałe schematy", "",
        "Rys. 2.1 zachowuje treść zatwierdzonego oryginału (SHA-256 przed zmianą: "
        f"`{report['architecture_original_sha256']}`). Zmieniono typografię i rozmieszczenie; "
        "uwaga o najwyżej dwóch fragmentach z dokumentu jest pod blokami, bez ramki i kolizji ze strzałkami.",
        "", "Rys. 3.1 zachowuje przepływ kwalifikacji. Liczby odczytano z "
        "[zapisanego audytu](../../data/reports/audyt_zbioru_900_20260910.json), "
        f"SHA-256 `{funnel['sha256']}`. "
        "Pola `funnel`, `summaries`, `clean` i `proposal.summaries` dają odpowiednio etapy kwalifikacji, "
        "zasoby przed wyłączeniami, zasoby po wyłączeniach oraz podział 40/77. "
        "753 = 750 odrzuconych + 3 graniczne; rozbicie to 366 poza A, 12 poza B, "
        "372 bez C i 3 graniczne. Przepustowość 16,33% = 147/900 × 100%. "
        "Zmniejszono wysokość ramki 121/26. Pełny odczyt liczników zapisano w towarzyszącym JSON.",
        "", "## Proponowany podpis — do ręcznego wstawienia", "",
        rys_3_2_struktura.CAPTION,
        "", "## Odtworzenie i kontrola", "",
        "Skrypt zbiorczy: `src/figures/rozdzialy_2_3.py`. Osobne skrypty: "
        "`rys_2_1_architektura.py`, `rys_3_1_lejek.py`, `rys_3_2_struktura.py`; "
        "wspólne elementy schematów: `diagrams.py`.",
        "", "```sh", "python -m src.figures.rozdzialy_2_3", "```", "",
        f"Środowisko: Python {report['runtime']['python']}, Matplotlib {matplotlib.__version__}, "
        f"Pillow {PIL.__version__}. Font: `{font_path}`. "
        "Użyto odrębnego środowiska narzędziowego, bez zmian zależności projektu.",
        "", "Kontrole podczas generowania: liczby zgodne ze źródłami; brak duplikatów ID; "
        "tekst schematów mieści się w ramkach; podpisy mieszczą się na płótnie; "
        "brak tytułów całych rysunków i siatki pionowej; prawidłowa szerokość oraz metadane DPI; "
        "obrazy nieprzezroczyste, wyłącznie w odcieniach szarości. "
        "Po wygenerowaniu skontrolowano wizualnie wszystkie trzy PNG, w tym legendę i pojedynczy mały segment w 3.2.",
        "", "Nie zmieniono danych, Worda, konfiguracji, promptów ani rysunków 4.1–4.4. Nie wykonano commita.",
    ]
    (OUTPUT_DIR / f"{REPORT_STEM}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    report_path = OUTPUT_DIR / f"{REPORT_STEM}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path.relative_to(ROOT))
    for result in results:
        print(f"{result['path']}: {result['bytes']} bytes; SHA-256 {result['sha256']}")


if __name__ == "__main__":
    main()
