"""Figure 4.2: the author's approved scatter-plot variant A."""

import json

from src.figures.rys_4_2_warianty import DATA, scatter_plot
from src.figures.style import apply_style


def build() -> dict:
    apply_style()
    result = scatter_plot("rys_4_2_wymiennosc.png", explain_parentheses=True)
    result["data"] = [
        {"configuration": name, "abstention_percent": abstention,
         "false_confirmation_percent": false_confirmation}
        for name, abstention, false_confirmation in DATA
    ]
    result["denominators"] = {"abstention": 77, "false_confirmation": 59}
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
