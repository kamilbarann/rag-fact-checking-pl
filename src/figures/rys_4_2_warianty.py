"""Render only the two figure 4.2 previews awaiting the author's style choice.

Run from the repository root:
    python -m src.figures.rys_4_2_warianty

Dependencies: matplotlib and Pillow. Data are the author's supplied percentages,
not recomputed estimates or model outputs. Existing final figures are preserved.
"""

import json

from matplotlib.ticker import MultipleLocator, PercentFormatter

from src.figures.style import (
    GRID,
    INK,
    MUTED,
    OUTPUT_DIR,
    apply_style,
    figure,
    horizontal_grid,
    percent,
    save_png,
)

# Configuration, abstention percentage (77 claims), false confirmation
# percentage (59 false claims). Values supplied by the author on 2026-09-14.
DATA = (
    ("B-LLM", 7.8, 15.3),
    ("B-RAG", 14.3, 13.6),
    ("G-LLM", 33.8, 3.4),
    ("G-RAG", 77.9, 1.7),
)
MARKERS = {"B-LLM": "o", "B-RAG": "s", "G-LLM": "^", "G-RAG": "D"}


def scatter_plot(
    output_name: str = "rys_4_2_wariant_a_punkty.png", *, explain_parentheses: bool = False,
) -> dict:
    fig = figure(9.3)
    bottom = 0.225 if explain_parentheses else 0.19
    ax = fig.add_axes((0.15, bottom, 0.80, 0.94 - bottom))
    xs = [row[1] for row in DATA]
    ys = [row[2] for row in DATA]
    ax.plot(xs, ys, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=2)
    # Labels avoid both the connecting segments and neighbouring labels.
    placement = ((8, 11, "left"), (20, 0, "left"), (10, 15, "left"), (-3, 13, "right"))
    for (name, abstention, false_confirmation), (dx, dy, align) in zip(DATA, placement):
        ax.scatter(
            abstention, false_confirmation, marker=MARKERS[name], s=37,
            facecolor="white", edgecolor=INK, linewidth=1.0, zorder=3,
        )
        label = f"{name}\n({percent(abstention)}; {percent(false_confirmation)})"
        ax.annotate(
            label, xy=(abstention, false_confirmation), xytext=(dx, dy),
            textcoords="offset points", ha=align,
            va="bottom" if dy > 0 else "top", fontsize=9.5, linespacing=1.2,
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Wstrzymania", labelpad=6)
    ax.set_ylabel("Fałszywe potwierdzenia", labelpad=7)
    horizontal_grid(ax)
    if explain_parentheses:
        fig.text(
            0.15, 0.067, "Nawiasy: (wstrzymania; fałszywe potwierdzenia).",
            fontsize=8, ha="left", color=MUTED,
        )
    fig.text(
        0.15, 0.027, "Mianowniki: wstrzymania 77; fałszywe potwierdzenia 59.",
        fontsize=8, ha="left", color=MUTED,
    )
    return save_png(
        fig, OUTPUT_DIR / output_name,
        description="Supplied percentages on quantitative axes. "
        "Dashed segments only connect configurations in increasing abstention order; "
        "they are not a regression, intervention effect, or fitted response curve.",
    )


def rank_preview() -> dict:
    fig = figure(9.3)
    ax = fig.add_axes((0.055, 0.21, 0.89, 0.60))
    ax.set_xlim(0, 1)
    ax.set_ylim(4.35, 0.65)
    left_x, right_x = 0.35, 0.65
    right_order = {
        row[0]: i + 1 for i, row in enumerate(sorted(DATA, key=lambda item: item[2]))
    }
    for rank in range(1, 5):
        ax.hlines(rank, left_x, right_x, color=GRID, linewidth=0.45, zorder=0)
    for left_rank, (name, abstention, false_confirmation) in enumerate(DATA, 1):
        right_rank = right_order[name]
        ax.plot(
            [left_x, right_x], [left_rank, right_rank],
            color=MUTED, linewidth=0.9, zorder=2,
        )
        ax.scatter(
            [left_x, right_x], [left_rank, right_rank],
            marker=MARKERS[name], s=34, facecolor="white",
            edgecolor=INK, linewidth=1.0, zorder=3,
        )
        ax.text(
            left_x - 0.035, left_rank,
            f"{name}  {percent(abstention)}", ha="right", va="center", fontsize=9.5,
        )
        ax.text(
            right_x + 0.035, right_rank,
            f"{name}  {percent(false_confirmation)}", ha="left", va="center", fontsize=9.5,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.23, 0.90, "Wstrzymania", ha="center", va="center", fontsize=10.5)
    fig.text(0.77, 0.90, "Fałszywe\npotwierdzenia", ha="center", va="center", fontsize=10.5)
    fig.text(
        0.5, 0.11, "Obie kolumny: kolejność od najmniejszej wartości u góry.",
        ha="center", fontsize=8.5,
    )
    fig.text(
        0.5, 0.066, "Położenie oznacza rangę, nie odległość w punktach procentowych.",
        ha="center", fontsize=8, color=MUTED,
    )
    fig.text(
        0.5, 0.027, "Mianowniki: wstrzymania 77; fałszywe potwierdzenia 59.",
        ha="center", fontsize=8, color=MUTED,
    )
    return save_png(
        fig, OUTPUT_DIR / "rys_4_2_wariant_b_rangi.png",
        description="Style preview B: two ranked columns (ascending top to bottom). "
        "Endpoint labels retain the supplied percentages. Vertical position is rank, "
        "not percentage magnitude. Lines connect the same configuration.",
    )


def main() -> None:
    font = apply_style()
    outputs = [scatter_plot(), rank_preview()]
    print(json.dumps({"font": str(font), "files": outputs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
