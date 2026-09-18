"""Figure 4.4: stacked stage medians, explicitly separate from total median."""

import hashlib
import json
import math

from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from src.figures.style import (
    INK, MUTED, OUTPUT_DIR, ROOT, apply_style, figure, number, save_png,
)

REPORT = ROOT / "data" / "runs" / "h3-bielik-001.json"
STAGES = ("kodowanie", "wyszukiwanie", "reranking", "generowanie")
STAGE_LABELS = ("Kodowanie zapytania", "Wyszukiwanie", "Reranking", "Generowanie")
FILLS = ("#f4f4f4", "#d4d4d4", "#ababab", "#626262")
HATCHES = ("///", "xx", "..", "/")
GROUPS = ("all_closed", "ok_only")


def load_report() -> dict:
    """Reject missing or invalid observations, with no synthetic fallback."""
    raw = REPORT.read_bytes()
    document = json.loads(raw)
    if document.get("id_przebiegu") != "h3-bielik-001" or document.get("complete") is not True:
        raise ValueError(f"Expected the complete formal H3 report: {REPORT}")
    rule = "closed_service_completion_ok_or_structural_error"
    if document.get("observation_rule") != rule:
        raise ValueError(f"Unexpected observation rule in {REPORT}")
    groups = {}
    for group in GROUPS:
        try:
            observations = document[group]["observations"]
            medians = {
                stage: document[group]["stages_ms"][stage]["median"]
                for stage in (*STAGES, "razem")
            }
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing H3 field in {REPORT}: {group}: {exc}") from exc
        if type(observations) is not int or observations <= 0:
            raise ValueError(f"Invalid observation count: {group}")
        for stage, value in medians.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid median for {group}.{stage}: {value!r}")
        if sum(medians[stage] for stage in STAGES) <= 0:
            raise ValueError(f"Nonpositive sum of stage medians: {group}")
        groups[group] = {"observations": observations, "medians_ms": medians}
    return {
        "path": str(REPORT.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "groups": groups,
    }


def build() -> dict:
    source = load_report()
    apply_style()
    fig = figure(10.0)
    ax = fig.add_axes((0.28, 0.32, 0.67, 0.59))
    positions = (1.75, 0.0)
    labels = []
    for group, y in zip(GROUPS, positions):
        row = source["groups"][group]
        values = row["medians_ms"]
        stack_sum = sum(values[stage] for stage in STAGES)
        row["sum_stage_medians_ms"] = stack_sum
        row["labelled_stages"] = []
        name = "Wszystkie zamknięte" if group == "all_closed" else "Zakończone werdyktem"
        labels.append(f"{name}\nn = {row['observations']}")
        left = 0.0
        for stage, fill, hatch in zip(STAGES, FILLS, HATCHES):
            value = values[stage]
            ax.barh(
                y, value, left=left, height=0.50, facecolor=fill,
                edgecolor=INK, linewidth=0.4, hatch=hatch,
            )
            if value / stack_sum >= 0.05:
                row["labelled_stages"].append(stage)
                label = f"{number(value)} ms"
                if stage == "generowanie":
                    ax.text(
                        left + value / 2, y, label, ha="center", va="center",
                        fontsize=9.5, color="white",
                        bbox={"facecolor": fill, "edgecolor": "none", "pad": 1.5},
                    )
                else:
                    ax.annotate(
                        label, xy=(left + value / 2, y + 0.27),
                        xytext=(1250, y + 0.53), ha="left", va="center", fontsize=9,
                        arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.6},
                    )
            left += value
        ax.text(
            11800, y - 0.46, f"Mediana całości: {number(values['razem'])} ms",
            ha="right", va="center", fontsize=9, color=MUTED,
        )
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=9)
    ax.set_ylim(-0.85, 2.60)
    ax.set_xlim(0, 12000)
    ax.set_xticks([0, 4000, 8000, 12000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 0)))
    ax.set_xlabel("Suma median etapów [ms]", labelpad=7)
    handles = [
        Patch(facecolor=fill, edgecolor=INK, linewidth=0.4, hatch=hatch, label=label)
        for label, fill, hatch in zip(STAGE_LABELS, FILLS, HATCHES)
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.56, 0.085),
        ncol=2, frameon=False, fontsize=8.5, columnspacing=1.8,
        handlelength=2.3, handleheight=1.1, labelspacing=0.7,
    )
    fig.text(
        0.5, 0.023, "Suma median etapów nie jest medianą czasu całkowitego.\n"
        "Kodowanie zapytania i wyszukiwanie, łącznie poniżej 30 ms, są w tej skali niewidoczne.",
        ha="center", va="bottom", fontsize=8, color=MUTED,
    )
    result = save_png(
        fig, OUTPUT_DIR / "rys_4_4_dekompozycja_czasu.png",
        description="Stage medians read from " + source["path"] + "; SHA-256 "
        + source["sha256"] + ". Stack lengths are SUMS of stage medians, "
        "not medians of total latency. Total latency medians are labelled separately. "
        "Only stages at least five percent of the stack are numerically labelled.",
    )
    result["source"] = source
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
