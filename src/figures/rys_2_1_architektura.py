"""Restyle the approved two-phase architecture without changing its content."""

import json

from src.figures.diagrams import arrow, block, canvas, frame, validate_blocks
from src.figures.style import MUTED, OUTPUT_DIR, apply_style, save_png


def build():
    apply_style()
    fig, ax = canvas(10.5)
    frame(ax, 0.20, 6.50, 12.60, 3.70, fill="#f7f7f7", linewidth=0.5)
    frame(ax, 0.20, 0.45, 12.60, 5.40, fill="#f7f7f7", linewidth=0.5)
    for y, title, subtitle in (
        (9.87, "Faza indeksowania", "offline, jednorazowo"),
        (5.52, "Faza weryfikacji", "online, dla każdego twierdzenia"),
    ):
        ax.text(0.50, y, title, fontsize=10, fontweight="bold", va="top")
        ax.text(0.50, y - 0.38, subtitle, fontsize=8.5, color=MUTED, va="top")
    offline = (
        ("Źródła korpusu", "gov.pl · GUS\nWikipedia PL"),
        ("Ekstrakcja", "treść zasadnicza\nnormalizacja"),
        ("Fragmenty", "512 tokenów\nzakładka 64"),
        ("Embeddingi", "BAAI/bge-m3\n1024 wymiary"),
        ("Indeks", "Qdrant, kosinus\n122 754\nfragmenty"),
    )
    online = (
        ("Twierdzenie", "wejście\nużytkownika"),
        ("Embedding", "bge-m3\nten sam model"),
        ("Wyszukiwanie\nsemantyczne", "20 kandydatów"),
        ("Reranking", "bge-reranker-\nv2-m3\n20 → 5\nfragmentów"),
        ("Werdykt", "Bielik 11B v3.0\n+ cytowania"),
    )
    starts = [0.35 + index * 2.5 for index in range(5)]
    blocks = []
    for contents, y, height in ((offline, 6.95, 2.0), (online, 2.15, 2.4)):
        for x, (title, body) in zip(starts, contents):
            blocks.append(block(ax, x, y, 2.3, height, title, body, title_size=9))
        for x in starts[:-1]:
            arrow(ax, (x + 2.32, y + height / 2), (x + 2.48, y + height / 2))
    # Route the index connection above the online nodes, clear of phase labels.
    ax.plot([11.5, 11.5, 6.5], [6.93, 6.05, 6.05], color="#222222", linewidth=0.7)
    arrow(ax, (6.5, 6.05), (6.5, 4.58))
    ax.text(
        9.0, 6.16, "przeszukiwanie indeksu", fontsize=8.5,
        fontstyle="italic", color=MUTED, ha="center", va="bottom",
    )
    ax.text(
        6.5, 1.30, "ograniczenie: najwyżej 2 fragmenty z jednego dokumentu",
        fontsize=8.5, ha="center", va="center",
    )
    validate_blocks(fig, blocks)
    return save_png(
        fig, OUTPUT_DIR / "rys_2_1_architektura.png",
        description="Two-phase architecture. Content retained from the author's "
        "approved original figure 2.1; shared Times New Roman print style. "
        "The document-diversity limit is an unboxed note, clear of all arrows.",
    )


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
