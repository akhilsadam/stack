"""Drawing one channel matrix, and the labels that go with it.

A *cell* is one (term, layer) pair's channel matrix.  It is drawn as a
matrix: the input channels across, the output channels down, the way a
matrix multiply reads.

The cells are drawn as patches rather than as an image, so the numbers
stay legible and a cell can be any size.
"""

from typing import Optional, Sequence

import torch

from .style import Scale

__all__ = ["draw_matrix_cell", "draw_value_cell", "label_box"]


def draw_matrix_cell(
    ax,
    matrix: torch.Tensor,
    scale: Scale,
    font_size: float = 6.5,
    fmt: str = "{:+.2f}",
    edge: str = "white",
    linewidth: float = 0.6,
):
    """Draw a ``(chan_out, chan_in)`` matrix on ``ax``.

    The inputs run across the cell and the outputs run down it, so the
    cell reads as the matrix it is.  Every tile carries its value.
    """
    from matplotlib.patches import Rectangle

    chan_out, chan_in = matrix.shape
    for k in range(chan_in):
        for o in range(chan_out):
            v = float(matrix[o, k])
            cx = k / chan_in
            cy = 1.0 - (o + 1) / chan_out
            cw = 1.0 / chan_in
            ch = 1.0 / chan_out

            ax.add_patch(Rectangle(
                (cx + 0.02 * cw, cy + 0.03 * ch),
                cw * 0.96, ch * 0.94,
                facecolor=scale.color(v), edgecolor=edge,
                linewidth=linewidth, transform=ax.transAxes,
            ))
            ax.text(
                cx + cw * 0.5, cy + ch * 0.5,
                fmt.format(v),
                ha="center", va="center", fontsize=font_size,
                color=scale.text_color(v), transform=ax.transAxes,
            )


def draw_value_cell(
    ax,
    values: Sequence[float],
    scale: Scale,
    font_size: float = 6.5,
    fmt: str = "{:+.2f}",
    edge: str = "white",
    linewidth: float = 0.6,
):
    """Draw a row of values -- one per channel -- across a cell.

    This is the constant's cell: the constant has no input channel, only
    an output one, so its weight is a row rather than a matrix.
    """
    from matplotlib.patches import Rectangle

    n = len(values)
    for o, value in enumerate(values):
        v = float(value)
        cx = o / n
        cy = 1.0 - 1.0 / n
        cw = 1.0 / n
        ch = 1.0 / n

        ax.add_patch(Rectangle(
            (cx + 0.02 * cw, cy + 0.03 * ch),
            cw * 0.96, ch * 0.94,
            facecolor=scale.color(v), edgecolor=edge,
            linewidth=linewidth, transform=ax.transAxes,
        ))
        ax.text(
            cx + cw * 0.5, cy + ch * 0.5,
            fmt.format(v),
            ha="center", va="center", fontsize=font_size,
            color=scale.text_color(v), transform=ax.transAxes,
        )


def label_box(
    ax,
    text: str,
    x: float,
    y: float,
    fontsize: float = 10.0,
    ha: str = "right",
    va: str = "center",
    facecolor: str = "0.88",
    edgecolor: str = "0.45",
    boxstyle: str = "round,pad=0.28",
    color: str = "0.1",
    style: Optional[str] = None,
    rotation: float = 0,
):
    """Write a label in a box, so it reads as a thing with a name.

    The operators and the constant are all named the same way -- a boxed
    label -- so the reader can tell at a glance which things are on the
    same footing.
    """
    return ax.text(
        x, y, text,
        ha=ha, va=va, fontsize=fontsize, color=color, style=style,
        rotation=rotation, transform=ax.transAxes,
        # bbox=dict(
        #     boxstyle=boxstyle,
        #     facecolor=facecolor,
        #     edgecolor=edgecolor,
        #     linewidth=0.8,
        # ),
    )
