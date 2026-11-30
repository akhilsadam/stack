"""Matrix and value cells; inputs across, outputs down."""

import torch
from .style import Scale

__all__ = ["draw_matrix_cell", "draw_value_cell", "label_box"]


def _tile(ax, xy, size, value, scale, font_size, fmt, edge, linewidth):
    from matplotlib.patches import Rectangle
    x, y = xy
    width, height = size
    ax.add_patch(Rectangle(
        (x + 0.02 * width, y + 0.03 * height), width * 0.96, height * 0.94,
        facecolor=scale.color(value), edgecolor=edge, linewidth=linewidth,
        transform=ax.transAxes,
    ))
    ax.text(x + width / 2, y + height / 2, fmt.format(value), ha="center", va="center",
            fontsize=font_size, color=scale.text_color(value), transform=ax.transAxes)


def draw_matrix_cell(ax, matrix: torch.Tensor, scale: Scale, font_size=6.5,
                     fmt="{:+.2f}", edge="white", linewidth=0.6):
    chan_out, chan_in = matrix.shape
    for k in range(chan_in):
        for o in range(chan_out):
            _tile(ax, (k / chan_in, 1 - (o + 1) / chan_out),
                  (1 / chan_in, 1 / chan_out), float(matrix[o, k]), scale,
                  font_size, fmt, edge, linewidth)


def draw_value_cell(ax, values, scale: Scale, font_size=6.5,
                    fmt="{:+.2f}", edge="white", linewidth=0.6):
    n = len(values)
    for o, value in enumerate(values):
        _tile(ax, (o / n, 1 - 1 / n), (1 / n, 1 / n), float(value), scale,
              font_size, fmt, edge, linewidth)


def label_box(ax, text, x, y, fontsize=10.0, ha="right", va="center",
              color="0.1", style=None, rotation=0, **_):
    return ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, color=color,
                   style=style, rotation=rotation, transform=ax.transAxes)
