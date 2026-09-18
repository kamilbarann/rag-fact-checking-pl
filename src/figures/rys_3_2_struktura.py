"""Single-panel domain/verdict counts, read from the frozen main-test export."""

from collections import Counter
import hashlib
import io
import json
import zipfile
from xml.etree import ElementTree

from matplotlib.patches import Patch

from src.figures.style import (
    INK, MUTED, OUTPUT_DIR, ROOT, apply_style, figure, horizontal_grid, save_png,
)

DATA_FILE = ROOT / "data/eval/twierdzenia_testowe.jsonl"
WORD_FILE = ROOT / "docs/Praca_Magisterska_kbaran_v20260914.docx"
CAPTION = "Rys. 3.2. Struktura części głównej zbioru ewaluacyjnego według domeny kryterium A i werdyktu. Źródło: opracowanie własne."
# Machine identifiers map to the domain names in table 3.7. Values are never
# encoded here: every count, including zeros, is computed from the input rows.
DOMAINS = (
    ("zdrowie_publiczne", "Zdrowie publiczne", "Zdrowie publiczne"),
    ("instytucje_europejskie", "Instytucje europejskie i międzynarodowe", "Instytucje europejskie\ni międzynarodowe"),
    ("bezpieczenstwo_panstwa", "Bezpieczeństwo państwa", "Bezpieczeństwo państwa"),
    ("ekologia_regulacyjna", "Ekologia w wymiarze regulacyjnym", "Ekologia w wymiarze\nregulacyjnym"),
    ("ratownictwo_kryzysowe", "Ratownictwo i zarządzanie kryzysowe", "Ratownictwo i zarządzanie\nkryzysowe"),
    ("procesy_wyborcze", "Procesy wyborcze", "Procesy wyborcze"),
    ("nadzor_finansowy", "Nadzór finansowy", "Nadzór finansowy"),
)


def load_counts():
    raw = DATA_FILE.read_bytes()
    records = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    ids = [row["id_twierdzenia"] for row in records]
    if len(records) != 77 or len(set(ids)) != len(ids):
        raise ValueError("Expected exactly 77 distinct main-test claims.")
    domains = {item[0] for item in DOMAINS}
    for row in records:
        if row["domena"] not in domains or row["werdykt"] not in {"falsz", "prawda"}:
            raise ValueError(f"Unexpected source label for {row['id_twierdzenia']}")
    counts = Counter((row["domena"], row["werdykt"]) for row in records)
    word_raw = WORD_FILE.read_bytes()
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(word_raw)) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    matches = []
    for table in document.iter(namespace + "tbl"):
        rows = [["".join(n.text or "" for n in cell.iter(namespace + "t"))
                 for cell in row.findall(namespace + "tc")]
                for row in table.findall(namespace + "tr")]
        if rows and rows[0] == ["Domena kryterium A", "Fałsz", "Prawda", "Razem"]:
            matches.append(rows)
    if len(matches) != 1:
        raise ValueError("Cannot identify the domain/verdict table 3.7 unambiguously.")
    word_counts = {row[0]: tuple(map(int, row[1:4])) for row in matches[0][1:]}
    rows = []
    for code, label, display in DOMAINS:
        false = counts[code, "falsz"]
        true = counts[code, "prawda"]
        if word_counts[label] != (false, true, false + true):
            raise ValueError(f"The main-test export and table 3.7 disagree: {label}")
        rows.append({"domain": code, "label": label, "display": display,
                     "false": false, "true": true, "total": false + true})
    totals = {key: sum(row[key] for row in rows) for key in ("false", "true", "total")}
    if word_counts["razem"] != (totals["false"], totals["true"], totals["total"]):
        raise ValueError("The main-test export and table 3.7 totals disagree.")
    return {
        "data_path": str(DATA_FILE.relative_to(ROOT)),
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "crosscheck_path": str(WORD_FILE.relative_to(ROOT)),
        "crosscheck_sha256": hashlib.sha256(word_raw).hexdigest(),
        "crosscheck_table": "3.7", "rows": rows, "totals": totals,
        "count_rule": "Count unique id_twierdzenia grouped by domena and werdykt; sum within domains and across all 77 records.",
    }


def build():
    source = load_counts()
    apply_style()
    fig = figure(11.6)
    ax = fig.add_axes((0.345, 0.23, 0.605, 0.72))
    fills = {"false": "#666666", "true": "#d4d4d4"}
    hatches = {"false": "/", "true": ".."}
    rows = source["rows"]
    positions = list(range(len(rows) - 1, -1, -1))
    for row, y in zip(rows, positions):
        left = 0
        for kind in ("false", "true"):
            value = row[kind]
            if value:
                ax.barh(
                    y, value, left=left, height=0.5, facecolor=fills[kind],
                    edgecolor=INK, linewidth=0.45, hatch=hatches[kind],
                )
                if value >= 2:
                    ax.text(
                        left + value / 2, y, str(value), ha="center", va="center",
                        fontsize=9.3, color="white" if kind == "false" else INK,
                        bbox={"facecolor": fills[kind], "edgecolor": "none", "pad": 0.7},
                    )
                else:
                    ax.annotate(
                        str(value), xy=(left + value / 2, y + 0.27),
                        xytext=(left + value / 2, y + 0.39), ha="center", va="center",
                        fontsize=9.3,
                        arrowprops={"arrowstyle": "-", "linewidth": 0.5, "color": INK},
                    )
            left += value
        ax.text(
            row["total"] + 1.2, y, f"razem {row['total']}", ha="left", va="center",
            fontsize=9, color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
        )
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.65, 6.65)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks(positions, [row["display"] for row in rows])
    ax.tick_params(axis="y", length=0, pad=8, labelsize=9)
    ax.set_xlabel("Liczba twierdzeń", labelpad=7)
    horizontal_grid(ax)
    fig.legend(
        handles=[Patch(facecolor=fills[key], edgecolor=INK, linewidth=0.45,
                       hatch=hatches[key], label=label)
                 for key, label in (("false", "Fałsz"), ("true", "Prawda"))],
        loc="lower center", bbox_to_anchor=(0.65, 0.055), ncol=2, frameon=False,
        fontsize=9, handlelength=2.0, columnspacing=2.2,
    )
    totals = source["totals"]
    fig.text(
        0.5, 0.018,
        f"{totals['total']} twierdzeń: {totals['false']} fałszywych i {totals['true']} prawdziwych.",
        ha="center", fontsize=8.3, color=MUTED,
    )
    result = save_png(
        fig, OUTPUT_DIR / "rys_3_2_struktura_zbioru.png",
        description="Single-panel main-test domain/verdict counts. Read from "
        + source["data_path"] + "; SHA-256 " + source["data_sha256"]
        + ". All counts independently cross-checked against table 3.7 in the thesis. "
        "No target-size panel, no invented exploratory target range.",
    )
    result["source"] = source
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
