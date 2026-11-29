"""The stack as a chain of matrix multiplications, running right to left.

Each op is one block that reads like ``A @ B``:

* the **input layer** on the left -- the terms, one row each, with the
  weight each term enters the mix with;
* the **output layer** on the right -- the *weights* proper, a little
  matrix per term: the in-channels down, the out-channels across;
* a **vertical spacer** between the two layers, where the terms are
  summed -- the sum the multiplication performs.

The stack runs right to left (the last op is leftmost), so the figure
reads the way the machine works: the read-out is on the right and the
first op is on the far left, waiting.

The constant ``1`` is the last term, on its own row below the block, so
it is visibly *added* rather than multiplied.
"""

from typing import Optional

import torch

from .data import WeightStack
from .style import Scale, color_proxy, save

__all__ = ["plot_weight_matmul"]


def plot_weight_matmul(
    stack: WeightStack,
    path: Optional[str] = None,
):
    """The stack as a chain of matrix multiplications, running right to left.

    Each op is one block that reads like ``A @ B``: the terms on the
    left, summed in the middle, the weights on the right.  The stack runs
    right to left, so op0 is the rightmost block and the last op the
    leftmost.

    The constant ``1`` is the last term, on its own row below the block,
    so it is visibly *added* rather than multiplied.
    """
    from matplotlib import pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    from jpcm import draw
    cmap = draw.cmap
    
    w = stack.ops
    n_ops, n_terms_p, chan_out, chan_in = w.shape
    labels = stack.labels()

    # the constant's weight is the affine's scale, one per out-channel
    const_w = stack.const_weights()

    # everything that is drawn shares one color scale
    allv = torch.cat([w.reshape(-1), const_w.reshape(-1)])
    scale = Scale(allv, cmap)

    # ---- the geometry of one op -----------------------------------------
    # The block is laid out in inches and then mapped onto the axes, so
    # the drawing does not depend on the figure's size.
    #
    #     | term names | values |  ||  |  weights  |
    #     |  (rotated) | (chan) |  ||  | (term x chan_out x chan_in) |
    #
    # The term axis runs *down* inside each layer, which is what makes the
    # sum read downwards; the layers sit side by side because the
    # multiplication contracts one against the other.

    term_h = 0.34           # inches per term row
    const_h = 0.30          # the constant's own row
    name_w = 0.34           # the term names (rotated, so narrow)
    val_w = 0.34            # one column per in-channel of the value layer
    spacer_w = 0.42         # the summation strip
    wgt_w = 0.26            # one column per in-channel of the weights
    block_gap = 0.55        # between two ops
    fig_pad = 1.9           # room for the titles and the color bar

    val_cols = chan_in
    wgt_cols = chan_in      # the matrix is chan_out rows, chan_in columns

    block_w = name_w + val_w * val_cols + spacer_w + wgt_w * wgt_cols
    fig_w = fig_pad + block_w * n_ops + block_gap * (n_ops - 1)
    fig_h = 1.7 + term_h * n_terms_p + const_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(
        1, n_ops, figure=fig,
        left=0.02, right=0.88, top=0.80, bottom=0.10,
        wspace=block_gap / block_w,
    )

    plot_h = term_h * n_terms_p + const_h      # the block's height, in inches

    # the stack runs right to left: the last op is the leftmost block, the
    # first op the rightmost.  The grid cell and the op index therefore run
    # in opposite directions.
    for cell, o in enumerate(reversed(range(n_ops))):
        ax = fig.add_subplot(gs[0, cell])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        # the block's own extent, in axes fractions
        def X(inch):
            return inch / block_w

        def Y(inch):
            """An inch offset from the *top* of the block."""
            return 1.0 - inch / plot_h

        def H(inch):
            return inch / plot_h

        # -- the input layer: the terms ---------------------------------
        x_val = name_w + val_w
        for t in range(n_terms_p):
            y = term_h * (t + 0.5)
            # the term's name, turned on its side so it fits the narrow
            # gutter and leaves the block to the picture
            ax.text(
                -0.02, Y(y), labels[t],
                ha="center", va="center", fontsize=7, rotation=90,
                transform=ax.transAxes,
            )
        # the values: one column per in-channel, one row per term
        vals = _term_values(stack, o)
        for t in range(n_terms_p):
            y = term_h * (t + 0.5)
            for k in range(chan_in):
                v = float(vals[t, k])
                frac = 0.0 if not scale.lim else min(1.0, abs(v) / scale.lim)
                bw = max(frac * val_w * 0.8, 0.006)
                cx = name_w + val_w * (k + 0.5)
                ax.add_patch(Rectangle(
                    (X(cx - bw / 2), Y(y) - H(term_h * 0.30) / 2),
                    X(bw), H(term_h * 0.30),
                    facecolor=scale.color(v), edgecolor="none",
                    transform=ax.transAxes,
                ))
            # a guide line from the term across into the summation strip
            ax.plot(
                [X(name_w + val_w * chan_in), X(x_val + spacer_w * 0.30)],
                [Y(y), Y(y)], color="0.75", lw=0.5, transform=ax.transAxes,
            )

        # -- the summation strip ----------------------------------------
        x_spc = name_w + val_w * val_cols
        for t in range(n_terms_p):
            y = term_h * (t + 0.5)
            ax.plot(
                [X(x_spc), X(x_spc + spacer_w * 0.70)],
                [Y(y), Y(y)], color="0.55", lw=0.7, transform=ax.transAxes,
            )
        # the sum arrow: every term's line joins one vertical arrow
        ax.annotate(
            "", xy=(X(x_spc + spacer_w * 0.45), Y(plot_h * 0.55)),
            xytext=(X(x_spc + spacer_w * 0.45),
                    Y(term_h * n_terms_p + const_h * 0.5)),
            xycoords=ax.transAxes, textcoords=ax.transAxes,
            arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.2),
        )
        ax.text(
            X(x_spc + spacer_w * 0.85), Y(term_h * n_terms_p * 0.5), "sum",
            ha="left", va="center", fontsize=6.5, color="0.35",
            transform=ax.transAxes,
        )

        # -- the output layer: the weights ------------------------------
        # the terms run down, the channels across: one little matrix per
        # term, the out-channels down and the in-channels across
        x_wgt = x_spc + spacer_w
        for t in range(n_terms_p):
            y = term_h * (t + 0.5)
            # one little matrix per term: chan_out rows, chan_in columns
            cell_h = term_h * 0.80 / chan_out
            cell_w = wgt_w * 0.88
            for c in range(chan_out):
                for k in range(chan_in):
                    v = float(w[o, t, c, k])
                    cx = x_wgt + wgt_w * k
                    cy = y - term_h * 0.40 + cell_h * c
                    ax.add_patch(Rectangle(
                        (X(cx), Y(cy + cell_h)),
                        X(cell_w), H(cell_h),
                        facecolor=scale.color(v), edgecolor="white",
                        linewidth=0.3, transform=ax.transAxes,
                    ))
                    ax.text(
                        X(cx + cell_w / 2), Y(cy + cell_h / 2),
                        "{:+.1f}".format(v),
                        ha="center", va="center", fontsize=4.5,
                        color=scale.text_color(v), transform=ax.transAxes,
                    )

        # -- the constant -----------------------------------------------
        # its own row, below the block: it is added, not multiplied
        y_const = term_h * n_terms_p + const_h * 0.5
        ax.text(
            -0.02, Y(y_const), "1",
            ha="center", va="center", fontsize=8, style="italic",
            rotation=90, transform=ax.transAxes,
        )
        # the constant's *value*: the affine's shift, one number per
        # channel.  It sits in the value layer as a label rather than as a
        # cell -- the layer's cells are per in-channel, and the constant
        # has one value for all of them -- but the channels each shift by
        # their own amount, so every shift is written out.
        ax.text(
            X(name_w + val_w * 0.10), Y(y_const),
            "offset {}".format(
                " ".join("{:+.3f}".format(float(v)) for v in stack.offsets[o])
            ),
            ha="left", va="center", fontsize=6, color="0.3",
            transform=ax.transAxes,
        )
        # the constant's weight -- the affine's scale, one per out-channel.
        # The scale is per out-channel, so its cells span the weights layer
        # whatever the in-channel count is.
        const_cell_w = (wgt_w * wgt_cols) / max(chan_out, 1)
        for c in range(chan_out):
            v = float(const_w[o, c])
            cx = x_wgt + const_cell_w * c
            ax.add_patch(Rectangle(
                (X(cx), Y(y_const + const_h * 0.22)),
                X(const_cell_w * 0.88), H(const_h * 0.44),
                facecolor=scale.color(v), edgecolor="white",
                linewidth=0.3, transform=ax.transAxes,
            ))
            ax.text(
                X(cx + const_cell_w * 0.44), Y(y_const),
                "{:+.1f}".format(v),
                ha="center", va="center", fontsize=4.5,
                color=scale.text_color(v), transform=ax.transAxes,
            )
        # the constant joins the sum too
        ax.plot(
            [X(name_w + val_w * val_cols), X(x_spc + spacer_w * 0.30)],
            [Y(y_const), Y(y_const)], color="0.75", lw=0.5,
            transform=ax.transAxes,
        )

        # the op's name, under the block
        ax.text(
            0.5, -0.015, "op{}".format(o),
            ha="center", va="top", fontsize=9, transform=ax.transAxes,
        )

    fig.suptitle(
        "stack as a chain of matrix multiplications   (runs right to left)",
        fontsize=11, y=0.97,
    )
    fig.text(
        0.5, 0.90,
        "each block: the terms on the left, summed in the middle, "
        "the weights on the right;  op0 is on the right, the last op on the left",
        ha="center", va="top", fontsize=8, color="0.35",
    )

    # the color bar, drawn from the head of the block
    cbar = fig.colorbar(
        color_proxy(scale, allv), ax=fig.axes, fraction=0.022, pad=0.015,
    )
    cbar.set_label("weight", fontsize=8)

    if path is not None:
        save(fig, path)
    return fig


def _term_values(stack: WeightStack, o: int):
    """The op's terms as read by the hinge: ``(n_terms, chan_in)``.

    The op mixes the terms by a matrix, so each term carries one number
    per in-channel.  That is what the input layer shows.
    """
    w = stack.ops
    n_terms_p, chan_in = w.shape[1], w.shape[3]
    # the weight each term carries, per in-channel, is the mux matrix
    # contracted with the term: for the picture we show the row's
    # magnitude, which is what the mix is making of the term.
    return w[o, :n_terms_p].sum(dim=1)
