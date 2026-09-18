"""Small helpers for diagrams drawn in centimetres with the shared print style."""

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.figures.style import INK, MUTED, WIDTH_CM, figure


def canvas(height_cm):
    fig = figure(height_cm)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_CM)
    ax.set_ylim(0, height_cm)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    return fig, ax


def frame(ax, x, y, width, height, *, fill="white", dashed=False, linewidth=0.65):
    patch = FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=0.07",
        facecolor=fill, edgecolor=MUTED if dashed else INK,
        linewidth=linewidth, linestyle=(0, (4, 3)) if dashed else "-",
    )
    ax.add_patch(patch)
    return patch


def block(ax, x, y, width, height, title, body="", *, title_size=9.4,
          body_size=8.5, fill="white", compact=False):
    patch = frame(ax, x, y, width, height, fill=fill)
    if compact:
        title_artist = ax.text(
            x + width / 2, y + height / 2, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold",
        )
        return patch, [title_artist]
    title_artist = ax.text(
        x + width / 2, y + height - 0.20, title, ha="center", va="top",
        fontsize=title_size, fontweight="bold", linespacing=1.12,
    )
    artists = [title_artist]
    if body:
        title_lines = len(title.splitlines())
        body_artist = ax.text(
            x + width / 2, y + height - 0.20 - title_lines * 0.35 - 0.14,
            body, ha="center", va="top", fontsize=body_size,
            color=MUTED, linespacing=1.18,
        )
        artists.append(body_artist)
    return patch, artists


def arrow(ax, start, end, *, dashed=False):
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8,
        linewidth=0.7, color=MUTED if dashed else INK,
        linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0,
    )
    ax.add_patch(patch)
    return patch


def validate_blocks(fig, blocks):
    """Check the actual font extents instead of trusting character counts."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, artists in blocks:
        bounds = patch.get_window_extent(renderer)
        previous = None
        for artist in artists:
            text_bounds = artist.get_window_extent(renderer)
            if (text_bounds.x0 < bounds.x0 or text_bounds.x1 > bounds.x1
                    or text_bounds.y0 < bounds.y0 or text_bounds.y1 > bounds.y1):
                raise ValueError(f"Text overflows its block: {artist.get_text()}")
            if previous is not None and previous.overlaps(text_bounds):
                raise ValueError(f"Block title and body overlap: {artist.get_text()}")
            previous = text_bounds
