"""Shared print style and fixed-size PNG export, with no font substitution."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

WIDTH_CM = 13.0
DPI = 300
FONT_FAMILY = "Times New Roman"
INK = "#222222"
MUTED = "#666666"
GRID = "#dedede"
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "docs" / "rysunki"


def apply_style() -> Path:
    """Fail explicitly if the requested font is unavailable."""
    try:
        font_path = Path(
            font_manager.findfont(
                font_manager.FontProperties(family=FONT_FAMILY),
                fallback_to_default=False,
            )
        )
    except ValueError as exc:
        raise RuntimeError(
            "Times New Roman is required. Install it before rendering; "
            "substitution with another font is disabled."
        ) from exc
    actual_family = font_manager.FontProperties(fname=font_path).get_name()
    if actual_family != FONT_FAMILY:
        raise RuntimeError(f"Unexpected font family: {actual_family}")
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.labelsize": 10,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.linestyle": "-",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "hatch.linewidth": 0.5,
        }
    )
    return font_path


def figure(height_cm: float):
    return plt.figure(figsize=(WIDTH_CM / 2.54, height_cm / 2.54), dpi=DPI)


def horizontal_grid(ax) -> None:
    ax.grid(False, axis="x", which="both")
    ax.grid(True, axis="y", which="major")


def percent(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + "%"


def number(value: float, decimals: int = 2) -> str:
    """Use Polish decimal punctuation and spaces between digit groups."""
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def save_png(fig, path: Path, *, description: str) -> dict:
    """Preserve the fixed canvas; tight cropping would change physical width.

    A 13 cm canvas at 300 dpi has a noninteger width (1535.433 pixels).
    PNG therefore stores 1535 pixels; set insertion width to 13 cm in Word.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_artists = list(fig.texts)
    for ax in fig.axes:
        text_artists.extend(ax.texts)
        # Locators also create ticks outside the view; those are not rendered.
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if low <= tick.get_loc() <= high:
                    text_artists.extend([tick.label1, tick.label2])
        text_artists.extend([ax.xaxis.label, ax.yaxis.label])
        if ax.get_title():
            raise ValueError("The figure must not contain a title.")
        if any(line.get_visible() for line in ax.get_xgridlines()):
            raise ValueError("Only horizontal grid lines are allowed.")
    for artist in text_artists:
        if not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer=renderer)
        if (
            box.x0 < -1 or box.y0 < -1
            or box.x1 > fig.bbox.width + 1
            or box.y1 > fig.bbox.height + 1
        ):
            raise ValueError(f"Text outside the fixed canvas: {artist.get_text()}")
    fig.savefig(
        path, dpi=DPI, bbox_inches=None,
        metadata={"Description": description, "Software": "Matplotlib"},
    )
    with Image.open(path) as image:
        expected_width = int(WIDTH_CM / 2.54 * DPI)
        if image.width != expected_width:
            raise RuntimeError(f"Unexpected PNG width: {image.width}")
        if any(abs(value - DPI) > 0.01 for value in image.info["dpi"]):
            raise RuntimeError("PNG resolution metadata does not match 300 dpi.")
        dimensions = image.size
    plt.close(fig)
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "pixels": list(dimensions),
        "dpi": DPI,
        "insertion_width_cm": WIDTH_CM,
    }
