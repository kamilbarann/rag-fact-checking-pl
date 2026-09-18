"""Render the approved set and a provenance report without running any models.

Run with Matplotlib and Pillow installed:
    python -m src.figures.rozdzial_4
"""

from datetime import datetime, timezone
import hashlib
import json
import platform

import matplotlib
import PIL

from src.figures import (
    rys_4_1_poprawnosc, rys_4_2_wymiennosc, rys_4_3_dostepnosc, rys_4_4_czas,
)
from src.figures.style import DPI, OUTPUT_DIR, ROOT, WIDTH_CM, apply_style, number

SCRIPT_NAMES = (
    "__init__.py", "style.py", "rys_4_1_poprawnosc.py", "rys_4_2_wymiennosc.py",
    "rys_4_2_warianty.py", "rys_4_3_dostepnosc.py", "rys_4_4_czas.py", "rozdzial_4.py",
)


def main() -> None:
    # Validate the sole file-based numeric input before overwriting any output.
    source = rys_4_4_czas.load_report()
    font = apply_style()
    modules = (
        rys_4_1_poprawnosc, rys_4_2_wymiennosc, rys_4_3_dostepnosc, rys_4_4_czas,
    )
    outputs = [module.build() for module in modules]
    for output in outputs:
        output["sha256"] = hashlib.sha256((ROOT / output["path"]).read_bytes()).hexdigest()
    if outputs[-1]["source"]["sha256"] != source["sha256"]:
        raise RuntimeError("The H3 report changed during rendering; discard the outputs.")
    source = outputs[-1]["source"]
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    versions = {
        "Python": platform.python_version(), "Matplotlib": matplotlib.__version__,
        "Pillow": PIL.__version__,
    }
    lines = [
        "# Rysunki rozdziału czwartego — raport wykonania",
        "", f"Wygenerowano: {stamp}.", "",
        "Wariant A rysunku 4.2 zatwierdzony przez autora 15 września 2026. "
        "Dane rysunków 4.1–4.3 pochodzą z wartości podanych przez autora w zleceniu. "
        "Rysunek 4.4 odczytuje istniejący raport H3. Generowanie nie wykonuje "
        "modeli, ponownej ewaluacji ani zmian konfiguracji eksperymentu.",
        "", "## Pliki PNG", "",
        "| Rysunek | Plik | Rozmiar [B] | Piksele | SHA-256 |",
        "|---|---|---:|---|---|",
    ]
    for i, output in enumerate(outputs, 1):
        path = ROOT / output["path"]
        dimensions = " × ".join(map(str, output["pixels"]))
        lines.append(
            f"| 4.{i} | [{output['path']}]({path.name}) | {output['bytes']} "
            f"| {dimensions} | `{output['sha256']}` |"
        )
    lines += [
        "", "## Format i odtwarzanie", "",
        f"Times New Roman, {DPI} dpi, projektowana szerokość {WIDTH_CM:g} cm. "
        "PNG ma 1535 pikseli szerokości, ponieważ 13 cm przy 300 dpi odpowiada "
        "1535,433 pikselom; podczas wstawiania do Worda należy ustawić dokładnie "
        "13,00 cm i zachować proporcje. Obrazów nie przycinano po renderowaniu.",
        "", f"Rzeczywiście użyty font: `{font}`.", "",
        "; ".join(f"{name} {version}" for name, version in versions.items()) + ".",
        "", "Wszystkie skrypty rysunków korzystają ze wspólnego `src/figures/style.py`. "
        "Kontrola eksportu odrzuca brak Times New Roman, tekst poza obszarem obrazu, "
        "tytuł wykresu, pionową siatkę i niewłaściwe wymiary lub dpi. "
        "Wykresy mają po jednej osi, białe tło, wyłącznie odcienie szarości i "
        "etykiety liczbowe. Dla segmentów H3 obowiązuje próg etykietowania 5%.",
        "", "Odtworzenie kompletu bez zmiany plików zależności repozytorium:",
        "", "```sh",
        f"uv run --no-project --with matplotlib=={matplotlib.__version__} "
        f"--with pillow=={PIL.__version__} python -m src.figures.rozdzial_4",
        "```", "", "## Znaczenie oznaczeń", "",
        "- 4.1: poprawność na wszystkich 77 twierdzeniach, ze wstrzymaniami i "
        "błędami strukturalnymi w mianowniku. Przerywana pionowa linia to baseline 76,6%.",
        "- 4.2: nawiasy oznaczają `(wstrzymania; fałszywe potwierdzenia)`. "
        "Pierwszy mianownik wynosi 77, drugi 59 (twierdzenia fałszywe). "
        "Linia łączy konfiguracje w rosnącej kolejności wstrzymań; nie jest "
        "regresją ani oszacowaniem efektu zmiany progu abstencji.",
        "- 4.3: Hit@20 = 40/77 (51,9%), Hit@5 po rerankingu = 31/77 (40,3%), "
        "Hit@5 dense = 24/77 (31,2%). Jednostką jest twierdzenie z co najmniej "
        "jednym trafieniem, a nie para twierdzenie–fragment. Piątki są wybierane "
        "równolegle z puli 20; nie są trzema kolejnymi stopniami odsiewu.",
        "- 4.3: klamra 31–40 oznacza 9/77 (11,7%) trafień obecnych w puli, "
        "nieobecnych po wyborze piątki po rerankingu. Nie odejmuje się 9 od 31 "
        "i nie jest to liczba strat względem piątki dense. Selekcja obejmuje "
        "również limit dwóch fragmentów z dokumentu.",
        "", "## Źródło i wartości H3", "",
        f"Plik: [`{source['path']}`](../../{source['path']}). "
        f"SHA-256: `{source['sha256']}`.",
        "", "Wymagane pola: `complete`, `id_przebiegu`, `observation_rule`, "
        "`all_closed.observations`, `ok_only.observations` oraz dla obu grup "
        "`stages_ms.{kodowanie,wyszukiwanie,reranking,generowanie,razem}.median`. "
        "Brak lub nieprawidłowa wartość zatrzymuje generowanie; nie ma wartości zastępczych.",
        "", "| Wielkość [ms] | Wszystkie zamknięte (n=200) | Tylko ok (n=155) |",
        "|---|---:|---:|",
    ]
    for stage, label in zip(rys_4_4_czas.STAGES, rys_4_4_czas.STAGE_LABELS):
        values = [source["groups"][group]["medians_ms"][stage] for group in rys_4_4_czas.GROUPS]
        lines.append(f"| {label} | {number(values[0])} | {number(values[1])} |")
    sums = [source["groups"][group]["sum_stage_medians_ms"] for group in rys_4_4_czas.GROUPS]
    totals = [source["groups"][group]["medians_ms"]["razem"] for group in rys_4_4_czas.GROUPS]
    lines += [
        f"| Suma median etapów — długość słupka | {number(sums[0])} | {number(sums[1])} |",
        f"| Mediana całości — osobna adnotacja | {number(totals[0])} | {number(totals[1])} |",
        "", "Zachowano zamówioną formę dwóch słupków skumulowanych. Ich długość "
        "odpowiada **sumie median etapów**, a nie medianie czasu całkowitego; "
        "pod słupkami podano odrębnie faktyczne mediany całości. Nie dopasowywano "
        "segmentów do mediany całości ani nie dodawano sztucznego etapu wyrównującego.",
        "", "Udział służący etykietowaniu segmentu to mediana etapu podzielona "
        "przez sumę median etapów. W obu wariantach próg 5% przekraczają wyłącznie "
        "reranking i generowanie. Etykiety rerankingu wyprowadzono nad segmenty, "
        "aby zachować czytelność przy szerokości 13 cm. Wszystkie cztery etapy "
        "pozostają w słupkach i legendzie; małych segmentów nie poszerzano sztucznie.",
        "", "Najtrudniejsze jest pokazanie dominacji generowania bez sugerowania, "
        "że suma median etapów stanowi dokładną dekompozycję mediany całkowitego czasu.",
        "", "## Skrypty", "", "| Plik | Rozmiar [B] | SHA-256 |", "|---|---:|---|",
    ]
    for name in SCRIPT_NAMES:
        path = ROOT / "src" / "figures" / name
        relative = str(path.relative_to(ROOT))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"| [{relative}](../../{relative}) | {path.stat().st_size} | `{digest}` |")
    lines += [
        "", "Stare podglądy A/B oraz wcześniejszy plik `rys_4_3_dekompozycja_czasu.png` "
        "nie należą do tego kompletu i nie zostały usunięte. Aktualny wykres czasu "
        "ma numer 4.4; nowy rysunek 4.3 przedstawia dostępność materiału.", "",
    ]
    report = OUTPUT_DIR / "raport_rysunkow_4_20260915.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "files": outputs, "report": str(report.relative_to(ROOT)),
        "report_bytes": report.stat().st_size, "versions": versions,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
