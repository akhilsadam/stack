"""The affine an op applies to its mixed value.

It used to live in the mux (``PostAffine``) and run after the muxing, so
the mux's report could not say what the op really did.  It is a stage of
its own now: the operator applies it, and it reports itself, so the report
shows the complete operation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from space.report import AffineReport
from .stage import Stage

eps = 1e-8

class MuxAffine(Stage):
    """``out = scale * mixed + shift``.

    The parametrization is the one the affine has always had: ``raw_scale *
    rate`` and ``raw_shift * rate``, starting at 1.0 and 0.0.

    As a stage it does two things.  In the forward it scales and shifts
    the value the op has mixed.  In the report it scales the weights the
    mux reported and carries the shift, so that the reported weights
    reconstruct the op's value exactly.

    The scale and shift are **per channel**: the value the affine gets is
    ``(B, C, *spatial)``, so a per-channel coefficient is what lets one op
    treat its channels differently.
    """

    def __init__(self, scale=1.0, shift=0.0, rate=0.1, chan=1):
        super().__init__()

        self.rate = rate
        self.chan = chan
        self.raw_scale = nn.Parameter(torch.full((chan,), float(scale)) / self.rate)
        self.raw_shift = nn.Parameter(torch.full((chan,), float(shift)) / self.rate)

    @property
    def affine_scale(self):
        return self.raw_scale * self.rate

    @property
    def affine_shift(self):
        return self.raw_shift * self.rate

    def forward(self, _in, *args):
        # _in: (B, C, *spatial); the scale is (C,), broadcast over the rest
        return self.affine_scale.reshape(self.chan, *([1] * (_in.dim() - 2))) * _in + \
            self.affine_shift.reshape(self.chan, *([1] * (_in.dim() - 2)))

    def report(self, **kwargs):
        return AffineReport(
            label=__class__.__name__,
            scale=self.affine_scale.detach(),
            offset=self.affine_shift.detach(),
        )

class MuxAffineLN(Stage):
    """``out = scale * mixed + shift``.
    """

    def __init__(self, scale=1.0, shift=0.0, rate=0.1):
        super().__init__()

        self.rate = rate
        self.raw_scale = nn.Parameter(torch.tensor(scale) / self.rate)
        self.raw_shift = nn.Parameter(torch.tensor(shift) / self.rate)

        self.affine_scale = self.raw_scale * self.rate
        self.affine_shift = self.raw_shift * self.rate

    def forward(self, _in, *args):
        # layer norm
        _mu = _in.mean()
        _std = _in.std() + eps
        _ln = (_in - _mu) / _std

        _shift = - _mu / _std
        _scale = 1 / _std

        _lscale = self.raw_scale * self.rate
        _lshift = self.raw_shift * self.rate

        _affine_scale = _scale * _lscale
        _affine_shift = _shift * _lscale + _lshift

        # cache
        self.affine_scale = _affine_scale.detach()
        self.affine_shift = _affine_shift.detach()

        return _lscale * _ln + _lshift

    def report(self, **kwargs):
        return AffineReport(
            label=__class__.__name__,
            scale=float(self.affine_scale),
            offset=float(self.affine_shift),
        )

class LN(Stage):

    def __init__(self):
        super().__init__()

        self.mu = torch.tensor(0.0)
        self.std = torch.tensor(1.0)

    def forward(self, _in, *args):
        # ... op
        mu = _in.mean(dim=list(range(len(_in.shape) - 1)), keepdim=True)
        std = _in.std(dim=list(range(len(_in.shape) - 1)), keepdim=True) + 1e-8
        self.mu = mu.detach()
        self.std = std.detach()
        return (_in - mu) / std

    def report(self, **kwargs):
        return AffineReport(
            label=__class__.__name__,
            scale=(1.0 / self.std).squeeze(),
            offset=(-self.mu / self.std).squeeze(),
        )