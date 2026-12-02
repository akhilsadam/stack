"""Stack weights as a matrix chain running right to left."""

import torch

from .data import WeightStack
from .layout import Figure, Frame, finish, weight_scale

__all__ = ["plot_weight_matmul"]


def plot_weight_matmul(
    stack: WeightStack,
    path=None,
    equation_latex=None,
):

    w = stack.ops
    n_ops, chan_out, chan_in, n_terms = w.shape
    labels = stack.labels()
    const_w = stack.const_weights()
    allv = torch.cat([w.reshape(-1), const_w.reshape(-1)])
    scale = weight_scale(allv)

    term_h = 0.34
    const_h = 0.30
    name_w = 0.34
    val_w = 0.34
    spacer_w = 0.42
    wgt_w = 0.26
    block_gap = 0.55
    fig_pad = 1.9

    block_w = name_w + val_w * chan_in + spacer_w + wgt_w * chan_in
    figure = Figure(
        (fig_pad + block_w * n_ops + block_gap * (n_ops - 1), 1.7 + term_h * n_terms + const_h),
        1, n_ops, left=0.02, right=0.88, top=0.80, bottom=0.10,
        wspace=block_gap / block_w,
    )

    plot_h = term_h * n_terms + const_h
    for cell, o in enumerate(reversed(range(n_ops))):
        ax = figure.cell(0, cell)

        frame = Frame(block_w, plot_h)
        x_val = name_w + val_w
        for t in range(n_terms):
            y = term_h * (t + 0.5)
            ax.text(
                -0.02, frame.y(y), labels[t],
                ha="center", va="center", fontsize=7, rotation=90,
                transform=ax.transAxes,
            )
        vals = _term_values(stack, o)
        for t in range(n_terms):
            y = term_h * (t + 0.5)
            for k in range(chan_in):
                v = float(vals[t, k])
                frac = 0.0 if not scale.lim else min(1.0, abs(v) / scale.lim)
                bw = max(frac * val_w * 0.8, 0.006)
                cx = name_w + val_w * (k + 0.5)
                frame.rect(ax, cx - bw / 2, y + term_h * 0.15, bw, term_h * 0.30, v, scale, edgecolor="none")
            ax.plot(
                [frame.x(name_w + val_w * chan_in), frame.x(x_val + spacer_w * 0.30)],
                [frame.y(y), frame.y(y)], color="0.75", lw=0.5, transform=ax.transAxes,
            )
        x_spc = name_w + val_w * chan_in
        for t in range(n_terms):
            y = term_h * (t + 0.5)
            ax.plot(
                [frame.x(x_spc), frame.x(x_spc + spacer_w * 0.70)],
                [frame.y(y), frame.y(y)], color="0.55", lw=0.7, transform=ax.transAxes,
            )
        ax.annotate(
            "", xy=(frame.x(x_spc + spacer_w * 0.45), frame.y(plot_h * 0.55)),
            xytext=(frame.x(x_spc + spacer_w * 0.45),
                    frame.y(term_h * n_terms + const_h * 0.5)),
            xycoords=ax.transAxes, textcoords=ax.transAxes,
            arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.2),
        )
        ax.text(
            frame.x(x_spc + spacer_w * 0.85), frame.y(term_h * n_terms * 0.5), "sum",
            ha="left", va="center", fontsize=6.5, color="0.35",
            transform=ax.transAxes,
        )
        x_wgt = x_spc + spacer_w
        for t in range(n_terms):
            y = term_h * (t + 0.5)
            cell_h = term_h * 0.80 / chan_out
            cell_w = wgt_w * 0.88
            for c in range(chan_out):
                for k in range(chan_in):
                    v = float(w[o, c, k, t])
                    cx = x_wgt + wgt_w * k
                    cy = y - term_h * 0.40 + cell_h * c
                    frame.tile(ax, cx, cy, cell_w, cell_h, v, scale)
        y_const = term_h * n_terms + const_h * 0.5
        ax.text(
            -0.02, frame.y(y_const), "1",
            ha="center", va="center", fontsize=8, style="italic",
            rotation=90, transform=ax.transAxes,
        )
        ax.text(
            frame.x(name_w + val_w * 0.10), frame.y(y_const),
            "offset {}".format(
                " ".join("{:+.3f}".format(float(v)) for v in stack.offsets[o])
            ),
            ha="left", va="center", fontsize=6, color="0.3",
            transform=ax.transAxes,
        )
        const_cell_w = (wgt_w * chan_in) / max(chan_out, 1)
        for c in range(chan_out):
            v = float(const_w[o, c])
            cx = x_wgt + const_cell_w * c
            frame.tile(ax, cx, y_const, const_cell_w * 0.88, const_h * 0.44, v, scale)
        ax.plot(
            [frame.x(name_w + val_w * chan_in), frame.x(x_spc + spacer_w * 0.30)],
            [frame.y(y_const), frame.y(y_const)], color="0.75", lw=0.5,
            transform=ax.transAxes,
        )
        ax.text(
            0.5, -0.015, "op{}".format(o),
            ha="center", va="top", fontsize=9, transform=ax.transAxes,
        )

    figure.fig.suptitle(
        "stack as a chain of matrix multiplications   (runs right to left)",
        fontsize=11, y=0.97,
    )
    figure.fig.text(
        0.5, 0.90,
        "each block: the terms on the left, summed in the middle, "
        "the weights on the right;  op0 is on the right, the last op on the left",
        ha="center", va="top", fontsize=8, color="0.35",
    )

    return finish(figure.fig, scale, allv, path, fraction=0.022, pad=0.015)


def _term_values(stack: WeightStack, o: int):
    """Sum out-channels: ``(n_terms, chan_in)``."""
    w = stack.ops
    return w[o].sum(dim=0).t().contiguous()
