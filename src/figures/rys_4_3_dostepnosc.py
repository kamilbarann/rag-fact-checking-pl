"""Figure 4.3: hit counts in the pool and two parallel selections of five."""

import json

from src.figures.style import (
    INK, MUTED, OUTPUT_DIR, apply_style, figure, horizontal_grid, percent, save_png,
)

DENOMINATOR = 77
POOL_HITS = 40
RERANK_HITS = 31
DENSE_HITS = 24


def build() -> dict:
    apply_style()
    fig = figure(10.0)
    ax = fig.add_axes((0.32, 0.25, 0.63, 0.67))
    positions = (3.2, 1.55, 0.0)
    counts = (POOL_HITS, RERANK_HITS, DENSE_HITS)
    labels = ("Pula szeroka\nHit@20", "Po rerankingu\nHit@5", "Wyszukiwanie gęste\nHit@5")
    for y, count in zip(positions, counts):
        ax.barh(y, count, height=0.48, color=MUTED, edgecolor=INK, linewidth=0.6)
        ax.text(
            count + 1.5, y, f"{count} z {DENOMINATOR} ({percent(100 * count / DENOMINATOR)})",
            ha="left", va="center", fontsize=9.2,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
        )
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlim(0, DENOMINATOR)
    ax.set_ylim(-0.7, 3.8)
    ax.set_xticks([0, 20, 40, 60, 77])
    ax.set_xlabel("Liczba twierdzeń z co najmniej jednym trafieniem", labelpad=7, fontsize=9)
    horizontal_grid(ax)
    # This bracket starts at the retained 31 and ends at the pool's 40.
    # It is neither a subtraction from 31 nor losses versus the dense top five.
    bracket_y = 2.15
    ax.plot(
        [RERANK_HITS, RERANK_HITS, POOL_HITS, POOL_HITS],
        [bracket_y - 0.12, bracket_y, bracket_y, bracket_y - 0.12],
        color=INK, linewidth=0.7,
    )
    lost = POOL_HITS - RERANK_HITS
    ax.text(
        POOL_HITS + 1.5, bracket_y,
        f"{lost} z {DENOMINATOR} ({percent(100 * lost / DENOMINATOR)})\n"
        "trafienie w puli 20,\nbrak w piątce po rerankingu",
        ha="left", va="center", fontsize=8.2, linespacing=1.2,
    )
    fig.text(
        0.5, 0.105, "Obie piątki to równoległe wybory z tej samej puli 20 kandydatów.",
        ha="center", fontsize=8.3,
    )
    result = save_png(
        fig, OUTPUT_DIR / "rys_4_3_dostepnosc_materialu.png",
        description="Claim-level Hit@20=40/77, reranked Hit@5=31/77, dense Hit@5=24/77. "
        "The nine lost hits compare the full pool with the reranked selection, "
        "not dense top-five with reranked top-five. The selections are parallel.",
    )
    result["data"] = {
        "denominator": DENOMINATOR, "pool_hits": POOL_HITS,
        "rerank_hits": RERANK_HITS, "dense_hits": DENSE_HITS,
        "pool_to_rerank_lost_hits": lost,
    }
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
