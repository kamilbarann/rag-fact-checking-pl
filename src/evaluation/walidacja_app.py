"""Keyboard coding of the blind validation sheets; writes answers to their own file.

    uv run --with streamlit streamlit run src/evaluation/walidacja_app.py

Never touches the judge journals, so it cannot show a rating even by mistake:
it reads only the sheets produced by `src.evaluation.walidacja_arkusze`. The
blank sheet is never overwritten either. Answers go to `<arkusz>.odpowiedzi.csv`
after every single entry, so an interrupted session loses nothing and resumes
where it stopped.

Typing is the whole interface. H2 takes one key, `t` or `n`, then Enter.
Faithfulness takes two, first the unsourced-content aspect and then citations,
so `tn` means no unsourced content and wrong citations. `p` goes back one unit.
"""
from __future__ import annotations

import csv
from pathlib import Path

import streamlit as st

KATALOG = Path("data/runs/walidacja-reczna-20260913")
ARKUSZE = {
    "Hit, pary twierdzenie-fragment": {
        "plik": KATALOG / "arkusz_hit.csv",
        "kolumny": ["rownowazny_kamil"],
        "pokaz": [("Twierdzenie", "twierdzenie"),
                  ("Uzasadnienie Demagoga", "uzasadnienie_demagoga"),
                  ("Fragment", "tekst_fragmentu")],
        "pytanie": "Czy fragment jest dowodowo rownowazny zrodlom Demagoga?  t / n",
    },
    "Wiernosc uzasadnien": {
        "plik": KATALOG / "arkusz_wiernosc.csv",
        "kolumny": ["bez_tresci_nieuzrodlowionych_kamil", "cytowania_poprawne_kamil"],
        "pokaz": [("Twierdzenie", "twierdzenie"), ("Werdykt", "werdykt"),
                  ("Uzasadnienie generatora", "uzasadnienie"),
                  ("Cytowania odczytane z pola odpowiedzi", "cytowania"),
                  ("Fragmenty w numeracji promptu", "fragmenty_tekst")],
        "pytanie": "Dwie litery: bez tresci nieuzrodlowionych, poprawnosc cytowan.  np. tn",
    },
}
ODPOWIEDZI = {"t": "tak", "n": "nie"}


def wczytaj(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def wczytaj_odpowiedzi(path: Path, kolumny: list[str]) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig") as handle:
        return {row["id_jednostki"]: {k: row.get(k, "") for k in kolumny}
                for row in csv.DictReader(handle)}


def zapisz_odpowiedzi(path: Path, kolumny: list[str], odpowiedzi: dict[str, dict]) -> None:
    tymczasowy = path.with_suffix(".tmp")
    with tymczasowy.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id_jednostki"] + kolumny, lineterminator="\n")
        writer.writeheader()
        for unit in sorted(odpowiedzi):
            writer.writerow({"id_jednostki": unit, **odpowiedzi[unit]})
    tymczasowy.replace(path)


st.set_page_config(page_title="Walidacja sedziego", layout="wide")
wybor = st.sidebar.radio("Arkusz", list(ARKUSZE), key="arkusz")
spec = ARKUSZE[wybor]
if not spec["plik"].exists():
    st.error(f"Brak {spec['plik']}. Najpierw uruchom src.evaluation.walidacja_arkusze.")
    st.stop()

wiersze = wczytaj(spec["plik"])
plik_odpowiedzi = spec["plik"].with_suffix(".odpowiedzi.csv")
stan = st.session_state.setdefault(wybor, {"odpowiedzi": wczytaj_odpowiedzi(plik_odpowiedzi, spec["kolumny"])})
odpowiedzi = stan["odpowiedzi"]

nieocenione = [row for row in wiersze if row["id_jednostki"] not in odpowiedzi]
st.sidebar.metric("Zakodowane", f"{len(odpowiedzi)} / {len(wiersze)}")
st.sidebar.progress(len(odpowiedzi) / len(wiersze))
st.sidebar.caption(f"Odpowiedzi: {plik_odpowiedzi}")

if not nieocenione:
    st.success("Komplet zakodowany.")
    st.dataframe([{"id_jednostki": u, **v} for u, v in sorted(odpowiedzi.items())],
                 use_container_width=True)
    st.stop()

biezacy = nieocenione[0]
st.caption(f"{biezacy['id_jednostki']}   ({len(odpowiedzi) + 1} z {len(wiersze)})")
for etykieta, pole in spec["pokaz"]:
    st.markdown(f"**{etykieta}**")
    st.write(biezacy[pole])
    st.divider()


def przyjmij() -> None:
    klucz = f"wejscie_{wybor}"
    tekst = st.session_state.get(klucz, "").strip().lower()
    st.session_state[klucz] = ""
    if tekst == "p" and odpowiedzi:
        ostatni = [row["id_jednostki"] for row in wiersze if row["id_jednostki"] in odpowiedzi][-1]
        odpowiedzi.pop(ostatni, None)
        zapisz_odpowiedzi(plik_odpowiedzi, spec["kolumny"], odpowiedzi)
        return
    litery = list(tekst)
    if len(litery) != len(spec["kolumny"]) or any(l not in ODPOWIEDZI for l in litery):
        st.session_state[f"blad_{wybor}"] = f"Oczekiwano {len(spec['kolumny'])} z t/n, dostalem {tekst!r}"
        return
    st.session_state[f"blad_{wybor}"] = ""
    odpowiedzi[biezacy["id_jednostki"]] = dict(zip(spec["kolumny"], (ODPOWIEDZI[l] for l in litery)))
    zapisz_odpowiedzi(plik_odpowiedzi, spec["kolumny"], odpowiedzi)


st.text_input(spec["pytanie"], key=f"wejscie_{wybor}", on_change=przyjmij,
              placeholder="t / n, p cofa o jedna pozycje")
if st.session_state.get(f"blad_{wybor}"):
    st.warning(st.session_state[f"blad_{wybor}"])
