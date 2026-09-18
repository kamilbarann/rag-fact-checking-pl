"""Figure 4.1: overall accuracy and the majority-class baseline."""

import json

from matplotlib.ticker import MultipleLocator, PercentFormatter

from src.figures.style import (
    INK, MUTED, OUTPUT_DIR, apply_style, figure, horizontal_grid, percent, save_png,
)

# Author-supplied point estimates; abstentions and structural errors count
# against accuracy (denominator: all 77 main-test claims).
DATA = (("B-LLM", 74.0), ("G-LLM", 62.3), ("B-RAG", 45.5), ("G-RAG", 16.9))
BASELINE = 76.6


def build() -> dict:
    apply_style()
    fig = figure(8.2)
    ax = fig.add_axes((0.17, 0.205, 0.78, 0.62))
    positions = list(range(len(DATA) - 1, -1, -1))
    for (name, value), y in zip(DATA, positions):
        ax.barh(y, value, height=0.48, color=MUTED, edgecolor=INK, linewidth=0.6)
        ax.text(value - 1.8, y, percent(value), ha="right", va="center", color="white")
    ax.set_yticks(positions, [row[0] for row in DATA])
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_ylim(-0.65, 3.65)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Poprawność ogólna", labelpad=7)
    horizontal_grid(ax)
    ax.axvline(BASELINE, color=INK, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.annotate(
        f"Baseline większościowy: {percent(BASELINE)}",
        xy=(BASELINE, 1), xycoords=ax.get_xaxis_transform(),
        xytext=(-3, 10), textcoords="offset points", ha="right", va="bottom",
        fontsize=9.5,
    )
    fig.text(
        0.5, 0.037, "Mianownik: 77 twierdzeń, łącznie ze wstrzymaniami i błędami formatu.",
        ha="center", color=MUTED, fontsize=8,
    )
    result = save_png(
        fig, OUTPUT_DIR / "rys_4_1_poprawnosc_ogolna.png",
        description="Overall accuracy on all 77 claims, structural errors and abstentions "
        "included. Author-supplied percentages. Majority baseline: 76.6 percent.",
    )
    result["data"] = {"configuration_percent": dict(DATA), "baseline_percent": BASELINE}
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
