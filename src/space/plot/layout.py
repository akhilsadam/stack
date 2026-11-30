"""Reusable matplotlib primitives for weight figures."""

import torch
from .style import Scale, color_proxy, save

__all__ = ["Figure", "Frame", "weight_scale", "finish"]


class Figure:
    def __init__(self, size, rows, cols, **grid):
        from matplotlib import pyplot as plt
        from matplotlib.gridspec import GridSpec
        self.fig = plt.figure(figsize=size)
        self.grid = GridSpec(rows, cols, figure=self.fig, **grid)

    def cell(self, row, col):
        ax = self.fig.add_subplot(self.grid[row, col])
        ax.set_axis_off()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        return ax


class Frame:
    """Map inches from the top-left of a cell to axes coordinates."""

    def __init__(self, width, height):
        self.width, self.height = width, height

    def x(self, value):
        return value / self.width

    def y(self, value):
        return 1.0 - value / self.height

    def h(self, value):
        return value / self.height

    def rect(self, ax, x, y, width, height, value=None, scale=None, **kwargs):
        from matplotlib.patches import Rectangle
        if value is not None:
            kwargs.setdefault("facecolor", scale.color(value))
        ax.add_patch(Rectangle(
            (self.x(x), self.y(y + height)), self.x(width), self.h(height),
            transform=ax.transAxes, **kwargs,
        ))

    def tile(self, ax, x, y, width, height, value, scale, fontsize=4.5,
             fmt="{:+.1f}", **kwargs):
        kwargs.setdefault("edgecolor", "white")
        kwargs.setdefault("linewidth", 0.3)
        self.rect(ax, x, y, width, height, value, scale, **kwargs)
        ax.text(self.x(x + width / 2), self.y(y + height / 2), fmt.format(value),
                ha="center", va="center", fontsize=fontsize,
                color=scale.text_color(value), transform=ax.transAxes)


def weight_scale(*values):
    from jpcm import draw
    return Scale(torch.cat([v.reshape(-1) for v in values]), draw.cmap)


def finish(fig, scale, values, path, horizontal=False, **colorbar):
    if horizontal:
        cax = fig.add_axes([0.17, 0.07, 0.34, 0.011])
        bar = fig.colorbar(color_proxy(scale, values), cax=cax, orientation="horizontal")
        bar.ax.tick_params(labelsize=7)
    else:
        fig.colorbar(color_proxy(scale, values), ax=fig.axes, **colorbar).set_label(
            "weight", fontsize=8
        )
    if path is not None:
        save(fig, path)
    return fig
