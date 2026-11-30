"""Weight table: terms down, layers across, output channels down each cell."""

import torch
from .cells import draw_matrix_cell, draw_value_cell, label_box
from .data import WeightStack
from .layout import Figure, finish, weight_scale

__all__ = ["plot_weight_projection"]


def plot_weight_projection(stack: WeightStack, path=None):
    """Draw every op and the readout with one shared color scale."""
    n_ops, chan_out, _, n_terms = stack.ops.shape
    const_w, const_v = stack.const_weights(), stack.const_values()
    weights = stack.ops * const_w[:, :, None, None]
    readout = stack.readout
    spatial = ()
    if readout.dim() > 2:
        spatial = readout.shape[2:]
        readout = readout.flatten(2).mean(-1)

    values = torch.cat([weights.reshape(-1), const_w.reshape(-1), readout.reshape(-1)])
    scale = weight_scale(values)
    cell_w, cell_h, const_h, gap = 1.05, 0.78, 0.52, 0.22
    ro_w = cell_w + 0.55
    figure = Figure(
        (2.1 + n_ops * (cell_w + gap) + ro_w, 1.6 + n_terms * (cell_h + 0.1) + const_h),
        n_terms + 1, n_ops + 1,
        left=0.15, right=0.95, top=0.85, bottom=0.05,
        wspace=gap / cell_w, hspace=0.1 / cell_h,
        height_ratios=[cell_h] * n_terms + [const_h],
        width_ratios=[cell_w] * n_ops + [ro_w],
    )
    for term, name in enumerate(stack.labels()[:-1]):
        first = None
        for op in range(n_ops):
            ax = figure.cell(term, op)
            draw_matrix_cell(ax, weights[op, :, :, term], scale)
            if term == 0:
                ax.text(0.5, 1.06, str(op), ha="center", va="bottom", fontsize=10,
                        transform=ax.transAxes)
            first = first or ax
        label_box(first, name, -0.05, 0.5, fontsize=10.5)

    for op in range(n_ops):
        ax = figure.cell(n_terms, op)
        draw_value_cell(ax, const_v[op], scale)
        if op == 0:
            label_box(ax, "1", -0.05, 0.75, fontsize=10.5)

    ax = figure.cell(slice(0, n_terms), n_ops)
    draw_matrix_cell(ax, readout.contiguous(), scale)
    ax.text(0.5, 1.06, "readout", ha="center", va="bottom", fontsize=10,
            transform=ax.transAxes)
    for channel in range(readout.shape[1]):
        ax.text((channel + 0.5) / readout.shape[1], 1.03, f"ch{channel}",
                ha="center", va="bottom", fontsize=9, color="0.3", transform=ax.transAxes)
    figure.fig.add_subplot(figure.grid[n_terms, n_ops]).set_axis_off()
    figure.fig.suptitle("Stack Weights", fontsize=13, y=0.97)

    captions = [(stack.spatial, "layer"), (spatial, "readout")]
    for i, (shape, name) in enumerate(filter(lambda item: item[0], captions)):
        shape = "x".join(map(str, shape))
        figure.fig.text(0.5, 0.935 - i * 0.035, f"{name} cells: mean over the {shape} field",
                        ha="center", va="top", fontsize=8.5, color="0.35")
    return finish(figure.fig, scale, values, path, horizontal=True)
