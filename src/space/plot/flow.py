"""Stack weights as a left-to-right pipeline."""

import torch

from .data import WeightStack
from .layout import Figure, Frame, finish, weight_scale

__all__ = ["plot_weight_flow"]


def plot_weight_flow(
    stack: WeightStack,
    path=None,
    equation_latex=None,
):
    from matplotlib.patches import FancyArrowPatch

    w = stack.ops
    n_ops, chan_out, chan_in, n_terms = w.shape
    labels = stack.labels()

    const_w = stack.const_weights()
    allv = torch.cat([w.reshape(-1), const_w.reshape(-1)])
    scale = weight_scale(allv)
    label_gutter = 0.28
    face_w = 1.00
    slab_h = 0.30
    depth = 0.075
    chan_gap = 0.030
    slab_gap = 0.50
    fig_pad = 2.0
    block_w = label_gutter + face_w + depth * n_terms
    figure = Figure(
        (fig_pad + block_w * n_ops + slab_gap * (n_ops - 1), 1.9 + slab_h * n_terms + depth * n_terms + 0.5),
        1, n_ops, left=0.02, right=0.88, top=0.80, bottom=0.10,
        wspace=slab_gap / block_w,
    )

    plot_h = slab_h * n_terms + depth * n_terms + 0.5

    for o in range(n_ops):
        ax = figure.cell(0, o)

        frame = Frame(block_w, plot_h)
        for t in range(n_terms):
            bx = label_gutter + depth * t
            by = depth * t
            for c in range(chan_out):
                for k in range(chan_in):
                    v = float(w[o, c, k, t])
                    cw = face_w / chan_out / chan_in * (1 - chan_gap)
                    cx = bx + face_w * (c + k / chan_in) / chan_out
                    cy = by + slab_h * t
                    frame.tile(ax, cx, cy, cw, slab_h * 0.86, v, scale, alpha=1 - 0.06 * t)
        frame.rect(ax, label_gutter, depth * n_terms, face_w, slab_h * n_terms,
                   facecolor="none", edgecolor="0.35", linewidth=1.0)
        for t in range(n_terms - 1):
            ax.plot(
                [frame.x(label_gutter + face_w),
                 frame.x(label_gutter + face_w + depth)],
                [frame.y(slab_h * t + depth * t),
                 frame.y(slab_h * (t + 1) + depth * (t + 1))],
                color="0.6", lw=0.6, transform=ax.transAxes,
            )
        for t in range(n_terms):
            ax.text(
                frame.x(label_gutter) - 0.03, frame.y(slab_h * t + depth * t + slab_h * 0.43),
                labels[t], ha="center", va="center", fontsize=7, rotation=90,
                transform=ax.transAxes,
            )
        y_const = slab_h * n_terms + depth * n_terms
        ax.text(
            frame.x(label_gutter) - 0.03, frame.y(y_const + 0.15), "1",
            ha="center", va="center", fontsize=8, style="italic",
            rotation=90, transform=ax.transAxes,
        )
        ax.text(
            frame.x(label_gutter + face_w) + 0.04, frame.y(y_const + 0.15),
            "offset {}".format(
                " ".join("{:+.3f}".format(float(v)) for v in stack.offsets[o])
            ),
            ha="left", va="center", fontsize=6, color="0.3",
            transform=ax.transAxes,
        )
        for c in range(chan_out):
            v = float(const_w[o, c])
            cw = face_w / chan_out * (1 - chan_gap)
            cx = label_gutter + face_w * c / chan_out
            frame.tile(ax, cx, y_const - 0.30, cw, 0.30, v, scale)
        ax.text(
            0.5, -0.015, "op{}".format(o),
            ha="center", va="top", fontsize=9, transform=ax.transAxes,
        )
        if o < n_ops - 1:
            y_out = slab_h * n_terms * 0.5 + depth * n_terms * 0.5
            ax.add_patch(FancyArrowPatch(
                (frame.x(label_gutter + face_w + depth * n_terms * 0.5), frame.y(y_out)),
                (frame.x(label_gutter + face_w + depth * n_terms * 0.5) + 0.14, frame.y(y_out)),
                transform=ax.transAxes,
                arrowstyle="-|>", mutation_scale=11,
                color="0.25", linewidth=1.4,
            ))
            ax.text(
                frame.x(label_gutter + face_w + depth * n_terms * 0.5) + 0.02,
                frame.y(y_out) + 0.035,
                "stack", ha="center", va="bottom", fontsize=6, color="0.25",
                transform=ax.transAxes,
            )

    figure.fig.suptitle(
        "stack as a left-to-right pipeline   (op0 first, read-out last)",
        fontsize=11, y=0.97,
    )
    figure.fig.text(
        0.5, 0.90,
        "each slab is one op: the terms are stacked behind the face, "
        "the channels cross it",
        ha="center", va="top", fontsize=8, color="0.35",
    )

    return finish(figure.fig, scale, allv, path, fraction=0.022, pad=0.15)
