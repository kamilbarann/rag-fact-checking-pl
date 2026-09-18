"""Retain the approved qualification flow, using counts from the saved audit."""

import hashlib
import json

from src.figures.diagrams import arrow, block, canvas, frame, validate_blocks
from src.figures.style import MUTED, OUTPUT_DIR, ROOT, apply_style, number, save_png

AUDIT = ROOT / "data/reports/audyt_zbioru_900_20260910.json"


def load_counts():
    raw = AUDIT.read_bytes()
    audit = json.loads(raw)
    funnel = audit["funnel"]
    summaries = audit["summaries"]
    outcomes = funnel["outcomes"]
    counts = {
        "reviewed": funnel["unique"], "qualified": outcomes["spelnia"],
        "not_qualified": outcomes["nie_spelnia"] + outcomes["graniczne"],
        "excluded_A": funnel["unique"] - funnel["A_yes"],
        "excluded_B": funnel["A_yes"] - funnel["A_and_B_yes"],
        "excluded_C": funnel["A_and_B_yes"] - outcomes["spelnia"] - outcomes["graniczne"],
        "borderline_C": outcomes["graniczne"], "binary_before": summaries["main"]["claims"],
        "exploratory_before": summaries["exploratory"]["claims"],
        "binary_after": audit["clean"]["main"]["claims"],
        "exploratory_after": audit["clean"]["exploratory"]["claims"],
        "development": audit["proposal"]["summaries"]["main_development"]["claims"],
        "main": audit["proposal"]["summaries"]["main_test"]["claims"],
        "reference_before": summaries["reference_before_priority"]["claims"],
        "reference_collisions": summaries["main_reference_overlap"]["claims"],
        "reference_after": summaries["reference"]["claims"],
        "batches": len(audit["parts"]), "codebook": audit["coding_provenance"]["codebook_version"],
    }
    # This figure is a restyling of the approved state, not a new qualification.
    expected = dict(zip(counts, (900, 147, 753, 366, 12, 372, 3, 121, 26, 117, 25,
                                 40, 77, 80, 28, 52, 3, 3)))
    if counts != expected:
        raise ValueError(f"Audit differs from the approved flow diagram: {counts}")
    return {"path": str(AUDIT.relative_to(ROOT)),
            "sha256": hashlib.sha256(raw).hexdigest(), "counts": counts}


def build():
    source = load_counts()
    c = source["counts"]
    apply_style()
    fig, ax = canvas(10.6)
    blocks = []
    blocks.append(block(
        ax, 0.35, 9.05, 7.6, 1.15, f"{c['reviewed']} ocenionych twierdzeń",
        "trzy partie, kodeks w wersji trzeciej", title_size=10.5, body_size=9,
        fill="#f3f3f3",
    ))
    blocks.append(block(
        ax, 0.35, 7.25, 7.6, 1.15, f"{c['qualified']} spełnia kryterium A + B + C",
        f"przepustowość kwalifikacji {number(100 * c['qualified'] / c['reviewed'])}%",
        title_size=10.2, body_size=9, fill="#f3f3f3",
    ))
    blocks.append(block(
        ax, 0.35, 5.70, 7.6, 0.65,
        f"{c['binary_before']} o werdykcie binarnym · {c['exploratory_before']} eksploracyjnych",
        title_size=9.2, fill="#f3f3f3", compact=True,
    ))
    blocks.append(block(
        ax, 0.35, 3.60, 7.6, 1.15,
        f"{c['binary_after']} binarnych · {c['exploratory_after']} eksploracyjnych",
        "po wyłączeniu opracowań widzianych wcześniej",
        title_size=10.2, body_size=9, fill="#f3f3f3",
    ))
    for start, end in ((9.02, 8.43), (7.22, 6.38), (5.67, 4.78)):
        arrow(ax, (4.15, start), (4.15, end))
    rejection_frame = frame(ax, 8.25, 6.95, 4.4, 2.85, dashed=True)
    rejection_texts = [ax.text(
        10.45, 9.48, f"{c['not_qualified']} niezakwalifikowane",
        ha="center", va="top", fontsize=9.5, fontweight="bold",
    )]
    for y, count, label in (
        (8.94, c["excluded_A"], "poza domenami kryterium A"),
        (8.46, c["excluded_B"], "nie spełnia kryterium B"),
        (7.98, c["excluded_C"], "brak sygnałów kryterium C"),
        (7.50, c["borderline_C"], "przypadki graniczne C"),
    ):
        rejection_texts.append(ax.text(
            8.43, y, f"{count}  {label}", fontsize=8.4, va="center", color=MUTED,
        ))
    blocks.append((rejection_frame, rejection_texts))
    arrow(ax, (4.18, 8.75), (8.22, 8.75), dashed=True)
    for x, count, label in (
        (0.35, c["development"], "część rozwojowa\ni pomiar H3"),
        (4.50, c["main"], "część główna"),
    ):
        patch = frame(ax, x, 1.45, 3.45, 1.50, linewidth=0.9)
        artists = [
            ax.text(x + 1.725, 2.64, str(count), ha="center", va="center",
                    fontsize=16, fontweight="bold"),
            ax.text(x + 1.725, 2.20, label, ha="center", va="top", fontsize=9.3,
                    color=MUTED, linespacing=1.15),
        ]
        blocks.append((patch, artists))
        arrow(ax, (4.15, 3.57), (x + 1.725, 2.98))
    ref_frame = frame(ax, 8.25, 1.90, 4.4, 1.0, fill="#f3f3f3")
    ref_text = ax.text(
        10.45, 2.40,
        f"grupa odniesienia: {c['reference_after']}\n"
        f"({c['reference_before']} kandydatów − {c['reference_collisions']} kolizji)",
        ha="center", va="center", fontsize=9.0, color=MUTED, linespacing=1.2,
    )
    blocks.append((ref_frame, [ref_text]))
    validate_blocks(fig, blocks)
    result = save_png(
        fig, OUTPUT_DIR / "rys_3_1_lejek_kwalifikacji.png",
        description="Approved qualification flow, restyled without requalification. "
        "Counts read from " + source["path"] + "; SHA-256 " + source["sha256"],
    )
    result["source"] = source
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
