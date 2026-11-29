"""How the weight plots look: one color scale, one set of fonts.

The color scale is what makes the cells comparable -- a color means the
same weight everywhere in a figure -- so it lives here rather than in each
plot.  The fonts live here too, so the three figures look like one family.

Nothing in here knows what a stack is; it only knows how to draw a number
as a color and how to write a label.
"""

from dataclasses import dataclass

import torch

__all__ = ["Scale", "Fonts", "color_proxy", "save"]


@dataclass
class Fonts:
    """The sizes the figures use, so they read as one family.

    ``title``     the figure's title.
    ``label``     an axis label -- a term name, a layer number.
    ``value``     a number written inside a tile.
    ``note``      a caption or a small aside.
    """

    title: float = 12.0
    label: float = 10.0
    value: float = 6.5
    note: float = 8.0


class Scale:
    """The color scale of a figure, shared by every cell in it.

    Keeping the scale in one object is what makes the cells comparable:
    a color means the same weight everywhere in the figure.  The scale is
    centred on zero and symmetric, so a weight and its negative read as
    equal magnitudes of opposite sign.
    """

    def __init__(self, values: torch.Tensor, cmap: str = "RdBu_r"):
        from matplotlib.colors import TwoSlopeNorm

        self.cmap = cmap
        flat = values.detach().to(torch.float32).cpu().reshape(-1)
        lim = float(flat.abs().max()) if flat.numel() else 0.0
        self.lim = lim
        self.norm = (
            TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim) if lim > 0 else None
        )

    def color(self, value: float):
        """The color of a value under the shared scale."""
        cm = self.cmap
        return cm(float(self.norm(value)))

    def text_color(self, value: float) -> str:
        """Black on the light middle, white on the saturated ends."""
        bval = sum(self.color(value)[:3]) / 3
        return "k" if bval > 0.5 else "w"


def color_proxy(scale: Scale, values: torch.Tensor):
    """A mappable for the color bar.

    The cells are drawn as patches rather than as an image, so the color
    bar needs a mappable of its own -- one that carries the shared norm
    and color map, and a dummy array for the bar to draw.
    """
    from matplotlib.cm import ScalarMappable

    m = ScalarMappable(norm=scale.norm, cmap=scale.cmap)
    m.set_array(values.detach().to(torch.float32).cpu().numpy())
    return m


def save(fig, path, dpi: int = 150):
    """Write the figure out.

    ``bbox_inches="tight"`` is deliberately *not* used: it re-crops the
    figure to whatever the artists happen to occupy, so two runs with
    slightly different text would come out with slightly different
    spacing.  The figures lay themselves out instead, so the space is the
    same every time.
    """
    fig.savefig(path, dpi=dpi)
    return path
