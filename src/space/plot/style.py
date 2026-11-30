"""Shared, zero-centred weight color scale."""

import torch

__all__ = ["Scale", "Fonts", "color_proxy", "save"]


class Fonts:
    title, label, value, note = 12.0, 10.0, 6.5, 8.0


class Scale:
    def __init__(self, values: torch.Tensor, cmap="RdBu_r"):
        from matplotlib.colors import TwoSlopeNorm
        self.cmap = cmap
        flat = values.detach().to(torch.float32).cpu().reshape(-1)
        self.lim = float(flat.abs().max()) if flat.numel() else 0.0
        self.norm = TwoSlopeNorm(vmin=-self.lim, vcenter=0.0, vmax=self.lim) if self.lim else None

    def color(self, value):
        return self.cmap(float(self.norm(value)))

    def text_color(self, value):
        return "k" if sum(self.color(value)[:3]) / 3 > 0.5 else "w"


def color_proxy(scale, values):
    from matplotlib.cm import ScalarMappable
    mappable = ScalarMappable(norm=scale.norm, cmap=scale.cmap)
    mappable.set_array(values.detach().to(torch.float32).cpu().numpy())
    return mappable


def save(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi)
    return path
