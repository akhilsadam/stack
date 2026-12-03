"""Matrix and value cells; inputs across, outputs down."""

import torch
from .style import Scale

__all__ = ["draw_matrix_cell", "draw_value_cell", "label_box"]

    
def _tex(label):
    return f"${label}$" if "\\" in label else label

def _tile(ax, xy, size, tensor, scale, font_size, fmt, edge, linewidth, name, idx):
    from matplotlib.patches import Rectangle
    x, y = xy
    width, height = size

    if tensor.numel() == 1:
        value = tensor.item()

        ax.add_patch(Rectangle(
            (x + 0.02 * width, y + 0.03 * height), width * 0.96, height * 0.94,
            facecolor=scale.color(value), edgecolor=edge, linewidth=linewidth,
            transform=ax.transAxes,
        ))
        ax.text(x + width / 2, y + height / 2, fmt.format(value), ha="center", va="center",
                fontsize=font_size, color=scale.text_color(value), transform=ax.transAxes)

    else:
        # assumes 2D; todo generalize to provide 2D view of ND object
        # plot with imshow
        name = _tex(name + '_' + idx)

        w = 0.75
        xm = 0.03
        ym = 0.03

        _ax = ax.inset_axes([x + xm * width, y + (1-w) * height, width * w, height * w])
        _ax.tick_params(labelsize=font_size)
        im = _ax.imshow(tensor, cmap = scale.cmap)

        cax = _ax.inset_axes([1.03, 0.0, 0.05, 1.0], transform=_ax.transAxes)
        cax.tick_params(labelsize=font_size)
        _ax.figure.colorbar(im, cax=cax)
        _ax.text(0.5, 1 - (1/w) + ym, name, ha="center", va="bottom",
                fontsize=font_size, color='k', transform=_ax.transAxes)
        

def draw_matrix_cell(ax, matrix: torch.Tensor, scale: Scale, font_size=6.5,
                     fmt="{:+.2f}", edge="white", linewidth=0.6, name='', transpose = False):
    if transpose:
        matrix = matrix.transpose(0, 1)

    chan_out, chan_in = matrix.shape[:2]
    for k in range(chan_in):
        for o in range(chan_out):
            idx = r'{' + str(k) + ',' + str(o) + r'}' if transpose else r'{' + str(o) + ',' + str(k) + r'}'
            _tile(ax, (k / chan_in, 1 - (o + 1) / chan_out),
                  (1 / chan_in, 1 / chan_out), matrix[o, k], scale,
                  font_size, fmt, edge, linewidth, name, idx)


def draw_value_cell(ax, values, scale: Scale, font_size=6.5,
                    fmt="{:+.2f}", edge="white", linewidth=0.6, name='', idx=''):
    n = len(values)
    for o, value in enumerate(values):
        _tile(ax, (o / n, 1 - 1 / n), (1 / n, 1 / n), value, scale,
              font_size, fmt, edge, linewidth, name, idx)

def label_box(ax, text, x, y, fontsize=10.0, ha="right", va="center",
              color="0.1", style=None, rotation=0, **_):
    return ax.text(x, y, _tex(text), ha=ha, va=va, fontsize=fontsize, color=color,
                   style=style, rotation=rotation, transform=ax.transAxes)
