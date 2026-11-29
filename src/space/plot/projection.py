"""The whole stack as one table: the terms down, the layers across.

The table has one **row** per thing that joins an op's sum and one
**column** per layer of the stack.  The vocabulary's terms are the rows;
the constant ``1`` is a row of its own, at the bottom, and it is named in
the same left-hand gutter as every other row -- so it reads as one more
thing in the sum, the way it actually is.

Each cell is that pair's channel matrix, drawn *as a matrix*: the output
channels run **down** the cell and the input channels run **across** it.

The read-out is the last column of the table.  It is not a layer -- it
does not mix the vocabulary's terms -- but it belongs in the same picture,
because it is the last thing the stack does: it mixes the stack's
*channels* into the single output.  So it gets one cell of its own,
spanning the table's rows, and it says which channels it holds.
"""

from typing import Optional

import torch

from .cells import draw_matrix_cell, draw_value_cell, label_box
from .data import WeightStack
from .style import Scale, color_proxy, save

__all__ = ["plot_weight_projection"]


def plot_weight_projection(
    stack: WeightStack,
    path: Optional[str] = None,
):
    """The stack as one table: the terms down, the layers across.

    One **row** per term of the vocabulary, one **column** per layer of
    the stack, and a row at the bottom for the constant ``1`` -- the
    affine's scale and shift, which is one more thing in every op's sum.
    The constant's row is named in the same gutter as the others, so it
    reads as one more term rather than as a footnote.

    Each cell is that (term, layer) pair's channel matrix, drawn *as a
    matrix*: the output channels run **down** the cell and the input
    channels run **across** it.

    The collected weight tensor is ``(n_ops, n_terms, chan_out, chan_in)``;
    the table is that tensor read the other way round, so the figure is
    the projection ``(term, chan_out, chan_in, op)``.

    The constant is the odd one out: it has no input channel, and its
    weight and value belong to the *layer* rather than to a term -- every
    op carries its own affine.  So its row is a row of **values** rather
    than a matrix: each cell holds the affine's scale for that layer, and
    the affine's shift is written out underneath, one number per channel.

    The **read-out** is the last column of the table.  It is not a layer:
    it does not mix the vocabulary's terms, but the stack's *channels* --
    so it gets ONE cell that spans the table's rows, holding the whole
    read-out matrix (the output channels down it, the stack's channels
    across it), and it carries its own channel names.  It has no affine
    either, so the constant's row stops before it.

    A *spatial* mux's weights vary from place to place, so a cell there
    holds the **mean** over space -- the figure says so, because a mean
    is not the weight at any one place.

    Every cell shares one color scale with every other cell, so a color
    means the same weight everywhere in the figure and two cells can be
    compared at a glance.
    """
    from matplotlib import pyplot as plt
    from jpcm import draw
    cmap = draw.cmap
    from matplotlib.gridspec import GridSpec

    w = stack.ops
    n_ops, n_terms_p, chan_out, chan_in = w.shape
    labels = stack.labels()

    # the constant: its weight is the affine's scale and its value is the
    # affine's shift, both one number per out-channel of each layer
    const_w = stack.const_weights()
    const_v = stack.const_values()

    # the scale multiplies the out-channel axis, which comes second
    w = w * const_w[:, None, :, None]

    # the read-out: the stack's channels mixed into the output channel(s).
    # Its terms are the *channels*, not the vocabulary's terms, so it is
    # a column of its own at the end of the table.
    ro = stack.readout
    ro_spatial = ()
    if ro.dim() > 2:
        # a spatial read-out keeps its spatial axes; they are averaged
        # away, because a cell can only hold one number for them
        ro_spatial = tuple(int(s) for s in ro.shape[2:])
        ro = ro.reshape(ro.shape[0], ro.shape[1], -1).mean(dim=-1)
    n_chan, ro_out = ro.shape

    # everything that is drawn shares one color scale
    allv = torch.cat([w.reshape(-1), const_w.reshape(-1), ro.reshape(-1)])
    scale = Scale(allv, cmap)

    # ---- the geometry --------------------------------------------------
    # A cell is a chan_out x chan_in grid of little tiles.  The sizes are
    # in inches, so the figure does not depend on how big it is drawn.
    cell_w = 1.05        # a cell's width
    cell_h = 0.78        # a cell's height
    gap = 0.22           # between two cells
    row_gap = 0.10       # between two rows, for the term names
    col_gap = 0.10       # between two columns, for the layer names
    gleft = 0.15
    gright= 0.95
    gtop = 0.85
    gbot = 0.05

    # room for the names down the left
    label_gutter = 0.5

    n_rows = n_terms_p          # the vocabulary's terms
    n_cols = n_ops              # the layers

    # the constant's row: the same cell width, but it is a row of values
    # rather than a matrix, so it is a little shorter
    const_h = 0.52

    # the read-out column is a little wider: it holds the whole matrix,
    # with the channels named down the side
    ro_w = cell_w + 0.55

    fig_w = label_gutter + n_cols * (cell_w + gap) + gap + ro_w + 0.70
    fig_h = 1.20 + n_rows * (cell_h + row_gap) + const_h + 0.40

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(
        n_rows + 1, n_cols + 1, figure=fig,
        left=gleft, right=gright, top=gtop, bottom=gbot,
        wspace=gap / cell_w, hspace=row_gap / cell_h,
        height_ratios=[cell_h] * n_rows + [const_h],
        width_ratios=[cell_w] * n_cols + [ro_w],
    )

    # ---- the cells ------------------------------------------------------
    # the axes are kept in a grid of their own: ``cells[r][c]`` is the
    # (row, column) cell.
    cells = []
    for row_i in range(n_rows):
        row = []
        for col_i in range(n_cols):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.set_axis_off()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            # W[op, term, out, in] -- read as a matrix, the inputs across
            draw_matrix_cell(ax, w[col_i, row_i], scale)
            row.append(ax)
        cells.append(row)

    # the read-out: ONE cell, spanning the table's rows, holding the
    # whole read-out matrix -- the output channels down it, the stack's
    # channels across it.
    ro_ax = fig.add_subplot(gs[:n_rows, n_cols])
    ro_ax.set_axis_off()
    ro_ax.set_xlim(0, 1)
    ro_ax.set_ylim(0, 1)
    draw_matrix_cell(ro_ax, ro.t().contiguous(), scale)

    # the constant's row: the affine's scale, one weight per out-channel.
    # It has no input channel, so it is a row of values rather than a
    # matrix.
    const_cells = []
    for c in range(n_cols):
        ax = fig.add_subplot(gs[n_rows, c])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        draw_value_cell(ax, const_v[c], scale)
        const_cells.append(ax)

    # the read-out has no affine, so the constant's row stops before it:
    # the constant does not join the read-out's sum.
    const_ro_ax = fig.add_subplot(gs[n_rows, n_cols])
    const_ro_ax.set_axis_off()

    # ---- the names down the left ---------------------------------------
    # the operators  so they read as the same kind of thing as
    # the constant and as each other
    for row_i in range(n_rows):
        label_box(cells[row_i][0], labels[row_i], -0.05, 0.5, fontsize=10.5)

    # the constant is named in the same gutter, the same way -- it is one
    # more term of the sum, so it is drawn as one more term.
    label_box(const_cells[0], "1", -0.05, 0.75, fontsize=10.5)

    # ---- the layer numbers across the top -------------------------------
    for col_i in range(n_cols):
        ax = cells[0][col_i]
        ax.text(0.5, 1.06, "{}".format(col_i),
                ha="center", va="bottom", fontsize=10, transform=ax.transAxes)

    # the read-out is named, not numbered: it is not a layer
    ro_ax.text(0.5, 1.06, "readout",
               ha="center", va="bottom", fontsize=10, transform=ro_ax.transAxes)

    # the read-out's columns are the stack's channels, not the vocabulary's
    # terms -- so the read-out carries its own names across the top
    for c in range(n_chan):
        ro_ax.text(
            (c + 0.5) / n_chan, 1.03, "ch{}".format(c),
            ha="center", va="bottom", fontsize=9, color="0.3",
            transform=ro_ax.transAxes,
        )

    fig.suptitle("Stack Weights", fontsize=13, y=0.97)

    # a caption for each part of the table that varies over space: the
    # layer cells and the readout cells answer to different fields, so
    # each says which field it was averaged over.
    captions = []
    if stack.is_spatial:
        shape = "x".join(str(s) for s in stack.spatial)
        captions.append(
            "layer cells: mean over the {} field".format(shape)
        )
    if ro_spatial:
        shape = "x".join(str(s) for s in ro_spatial)
        captions.append(
            "readout cells: mean over the {} field".format(shape)
        )
    for i, caption in enumerate(captions):
        fig.text(
            0.5, 0.935 - i * 0.035, caption,
            ha="center", va="top", fontsize=8.5, color="0.35",
        )

    # ---- the color bar --------------------------------------------------
    # it is drawn in its own axes on the right, so it does not steal
    # width from the table (which is what a figure-level color bar does)
    # cax = fig.add_axes([0.945, 0.34, 0.011, 0.34])
    cax = fig.add_axes([gleft + 0.02, gbot + 0.02, 0.34, 0.011])
    cbar = fig.colorbar(color_proxy(scale, allv), cax=cax, orientation='horizontal')
    # cbar.set_label("weight", fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    if path is not None:
        save(fig, path)
    return fig
