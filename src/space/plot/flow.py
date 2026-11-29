"""The stack as a left-to-right pipeline, drawn in depth.

Every op is a **slab**: the terms come in on its near face, the channels
cross it, and the out-channels come out the other side.  The terms are
stacked behind each other (each one drawn a little higher and further
back, the way a stack of sheets reads in perspective), so the figure has
depth and the order of operations is unmistakable: op0 on the left, the
last op on the right.

The slab's face is the mux matrix -- the terms down, the out-channels
across -- and the wires running from one slab to the next are the
stack's channels, which is what actually flows between the ops.

The constant ``1`` rides at the bottom of every slab: it is the term
that is *added* rather than multiplied.
"""

from typing import Optional

import torch

from .data import WeightStack
from .style import Scale, color_proxy, save

__all__ = ["plot_weight_flow"]


def plot_weight_flow(
    stack: WeightStack,
    path: Optional[str] = None,
):
    """The stack as a pipeline running left to right, drawn in depth.

    Every op is a **slab**: the terms come in on its near face, the
    channels cross it, and the out-channels come out the other side.  The
    terms are stacked behind each other (each one drawn a little higher
    and further back, the way a stack of sheets reads in perspective), so
    the figure has depth and the order of operations is unmistakable:
    op0 on the left, the last op on the right.

    The slab's face is the mux matrix -- the terms down, the out-channels
    across -- and the wires running from one slab to the next are the
    stack's channels, which is what actually flows between the ops.

    The constant ``1`` rides at the bottom of every slab: it is the term
    that is *added* rather than multiplied.
    """
    from matplotlib import pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyArrowPatch, Rectangle
    from jpcm import draw
    cmap = draw.cmap

    w = stack.ops
    n_ops, n_terms_p, chan_out, chan_in = w.shape
    labels = stack.labels()

    const_w = stack.const_weights()
    allv = torch.cat([w.reshape(-1), const_w.reshape(-1)])
    scale = Scale(allv, cmap)

    # ---- the geometry of one slab --------------------------------------
    # A slab is drawn in perspective: the front face is a rectangle, and
    # the terms are stacked behind it, each offset up and to the right by
    # a little, so the stack of terms reads as depth.
    #
    # The block's own footprint is wider than the face, because the terms
    # recede to the right; the gutter for the names sits on the *left* of
    # the face, so the names never land on the cells.
    label_gutter = 0.28         # the rotated names, left of the face
    face_w = 1.00               # the face's width, in inches
    slab_h = 0.30               # a term row's height
    depth = 0.075               # how far a term is pushed back
    chan_gap = 0.030            # the gap between two out-channels
    slab_gap = 0.50             # between two slabs
    fig_pad = 2.0

    # the block's footprint: the gutter, the face, and the depth the
    # terms recede into -- all of it fits inside one grid cell
    block_w = label_gutter + face_w + depth * n_terms_p
    fig_w = fig_pad + block_w * n_ops + slab_gap * (n_ops - 1)
    fig_h = 1.9 + slab_h * n_terms_p + depth * n_terms_p + 0.5

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(
        1, n_ops, figure=fig,
        left=0.02, right=0.88, top=0.80, bottom=0.10,
        wspace=slab_gap / block_w,
    )

    plot_h = slab_h * n_terms_p + depth * n_terms_p + 0.5

    for o in range(n_ops):
        ax = fig.add_subplot(gs[0, o])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        def X(inch):
            return inch / block_w

        def Y(inch):
            return 1.0 - inch / plot_h

        def H(inch):
            return inch / plot_h

        # -- the slab's body: a slab in perspective ----------------------
        # the depth direction is up and to the right
        for t in range(n_terms_p):
            # the t-th term is pushed back by t * depth
            bx = label_gutter + depth * t
            by = depth * t
            for c in range(chan_out):
                for k in range(chan_in):
                    v = float(w[o, t, c, k])
                    # the face is one cell per (term, out-channel); the
                    # in-channel splits the cell's width, because the mix
                    # sums over the in-channels
                    cw = face_w / chan_out / chan_in * (1 - chan_gap)
                    cx = bx + face_w * (c + k / chan_in) / chan_out
                    cy = by + slab_h * t
                    ax.add_patch(Rectangle(
                        (X(cx), Y(cy + slab_h * 0.86)),
                        X(cw), H(slab_h * 0.86),
                        facecolor=scale.color(v), edgecolor="white",
                        linewidth=0.3, transform=ax.transAxes,
                        alpha=1.0 - 0.06 * t,
                    ))
                    ax.text(
                        X(cx + cw / 2), Y(cy + slab_h * 0.43),
                        "{:+.1f}".format(v),
                        ha="center", va="center", fontsize=4.5,
                        color=scale.text_color(v), transform=ax.transAxes,
                    )

        # the slab's outline: the front face and the back edge
        ax.add_patch(Rectangle(
            (X(label_gutter), Y(slab_h * n_terms_p + depth * n_terms_p)),
            X(face_w), H(slab_h * n_terms_p),
            fill=False, edgecolor="0.35", linewidth=1.0,
            transform=ax.transAxes,
        ))
        # the connectors between the terms -- the stack of sheets
        for t in range(n_terms_p - 1):
            ax.plot(
                [X(label_gutter + face_w),
                 X(label_gutter + face_w + depth)],
                [Y(slab_h * t + depth * t),
                 Y(slab_h * (t + 1) + depth * (t + 1))],
                color="0.6", lw=0.6, transform=ax.transAxes,
            )

        # -- the term names, in the gutter left of the face --------------
        for t in range(n_terms_p):
            ax.text(
                X(label_gutter) - 0.03, Y(slab_h * t + depth * t + slab_h * 0.43),
                labels[t], ha="center", va="center", fontsize=7, rotation=90,
                transform=ax.transAxes,
            )

        # -- the constant, riding at the bottom -------------------------
        y_const = slab_h * n_terms_p + depth * n_terms_p
        ax.text(
            X(label_gutter) - 0.03, Y(y_const + 0.15), "1",
            ha="center", va="center", fontsize=8, style="italic",
            rotation=90, transform=ax.transAxes,
        )
        # the affine's shift, one number per channel: every channel shifts
        # by its own amount, so every shift is written out.
        ax.text(
            X(label_gutter + face_w) + 0.04, Y(y_const + 0.15),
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
            ax.add_patch(Rectangle(
                (X(cx), Y(y_const)),
                X(cw), H(0.30),
                facecolor=scale.color(v), edgecolor="white",
                linewidth=0.3, transform=ax.transAxes,
            ))
            ax.text(
                X(cx + cw / 2), Y(y_const + 0.15),
                "{:+.1f}".format(v),
                ha="center", va="center", fontsize=4.5,
                color=scale.text_color(v), transform=ax.transAxes,
            )

        # the op's name, under the slab
        ax.text(
            0.5, -0.015, "op{}".format(o),
            ha="center", va="top", fontsize=9, transform=ax.transAxes,
        )

        # -- the flow: the channels wire into the next slab -------------
        if o < n_ops - 1:
            y_out = slab_h * n_terms_p * 0.5 + depth * n_terms_p * 0.5
            ax.add_patch(FancyArrowPatch(
                (X(label_gutter + face_w + depth * n_terms_p * 0.5), Y(y_out)),
                (X(label_gutter + face_w + depth * n_terms_p * 0.5) + 0.14, Y(y_out)),
                transform=ax.transAxes,
                arrowstyle="-|>", mutation_scale=11,
                color="0.25", linewidth=1.4,
            ))
            ax.text(
                X(label_gutter + face_w + depth * n_terms_p * 0.5) + 0.02,
                Y(y_out) + 0.035,
                "stack", ha="center", va="bottom", fontsize=6, color="0.25",
                transform=ax.transAxes,
            )

    fig.suptitle(
        "stack as a left-to-right pipeline   (op0 first, read-out last)",
        fontsize=11, y=0.97,
    )
    fig.text(
        0.5, 0.90,
        "each slab is one op: the terms are stacked behind the face, "
        "the channels cross it",
        ha="center", va="top", fontsize=8, color="0.35",
    )

    cbar = fig.colorbar(
        color_proxy(scale, allv), ax=fig.axes, fraction=0.022, pad=0.15,
    )
    cbar.set_label("weight", fontsize=8)

    if path is not None:
        save(fig, path)
    return fig
