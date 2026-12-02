"""Weight table: terms down, layers across, output channels down each cell."""

import torch
from .cells import draw_matrix_cell, draw_value_cell, label_box
from .data import WeightStack
from .layout import Figure, finish, weight_scale

__all__ = ["plot_weight_projection"]


def plot_weight_projection(stack: WeightStack, path=None, equation_latex=None):
    """Draw every op and the readout with one shared color scale.

    ``equation_latex`` is the simplified stack equation in LaTeX (no surrounding
    ``$``); when given it is rendered as the figure's title in mathtext, so the
    picture names the function the weights spell -- including the spatial
    read-out's ``\\delta_{j,i}`` field symbols.
    """
    n_ops, chan_out, _, n_terms = stack.ops.shape
    const_w, const_v = stack.const_weights(), stack.const_values()
    weights = stack.ops * const_w[:, :, None, None]
    readout = stack.readout # Cout Cin, [spatial...]
    spatial = stack.readout_spatial

    values = torch.cat([weights.reshape(-1), const_w.reshape(-1), readout.reshape(-1)])
    scale = weight_scale(values)
    cell_w, cell_h, const_h, gap = 1.05, 0.78, 0.52, 0.22
    ro_w = cell_w + 0.55
    figure = Figure(
        (2.1 + n_ops * (cell_w + gap) + ro_w, 1.6 + n_terms * (cell_h + 0.1) + const_h),
        n_terms + 1, n_ops + 1,
        left=0.15, right=0.90, top=0.85, bottom=0.05,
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
    draw_matrix_cell(ax, readout.contiguous().transpose(0, 1), scale)
    ax.text(0.5, 1.00, "feature maps", ha="center", va="bottom", fontsize=10,
            transform=ax.transAxes)

    figure.fig.add_subplot(figure.grid[n_terms, n_ops]).set_axis_off()
    if equation_latex:
        # the equation names what the weights compute; wrap it in mathtext so
        # the sympy ``\delta_{j,i}`` field symbols and operator nests render
        # as math rather than as literal backslash text
        figure.fig.suptitle(f"${equation_latex}$", fontsize=11, y=0.97)
    else:
        figure.fig.suptitle("Stack Weights", fontsize=13, y=0.97)
    return finish(figure.fig, scale, values, path, horizontal=True)
