"""The mux: how an op mixes its terms into its value.

A mux holds a **weight matrix** rather than a weight vector::

    W : (n_terms, chan_out, chan_in)          non-spatial
    W : (n_terms, chan_out, chan_in, *spatial) spatial

and the op's value is the matrix contraction of the terms against it::

    out[b, c_out, s] = sum_t sum_k  W[t, c_out, c_in] * term[b, c_in, s, t]

The matrix is laid out **outputs first, inputs second** -- the same way a
linear layer's weight reads, so nothing has to be permuted to use it.

For ``chan_in == chan_out == 1`` this is exactly the linear combination of
terms the machine has always done -- ``sum_t W[t] * term[t]`` -- so the
single-channel case is not a special case, it is the same contraction with a
``(n, 1, 1)`` matrix.  Nothing in this file branches on the channel count.

Terms that come from the fixed inputs (``q``, ``psi``, ...) have one channel;
they are **tiled** up to ``chan`` before the contraction, so ``chan_in`` is
always ``chan``.  That is what keeps the contraction to a single einsum.

Every mux keeps exactly **one** parameter, named ``weights``.  A mux that
wants a probability gets it *from* its weights (see ``space/param/mux_old.py``
for the parked muxes that used to carry a separate logit matrix).

The shape conventions and the reasoning behind them are written up in
``space/param/doc.md``.
"""

import math
import torch
import torch.nn as nn

from space.util import eps, einsum_labels
from space.report import MuxReport, select_channels

from .mag import mag, mag_field

__all__ = [
    "Mux",
    "TernaryMuxV4",
    "TernaryMuxV4Spatial",
    "ReadoutMux",
    "SpatialReadoutMux",
    "spatial_shape",
]


def spatial_shape(grid):
    """The spatial part of a grid: everything after the batch and channel.

    (B, C, H, W) -> (H, W);  (B, W) -> (W,)
    """
    g = tuple(grid)
    if len(g) >= 3:
        return g[2:]
    return g[1:]


# the old private name, kept because other modules import it
_spatial_shape = spatial_shape


def _signed_report(weights, alive, label):
    """Report of a signed weight mux: the weight *is* the answer."""
    ids, w, mask = select_channels(weights, alive)
    return MuxReport(ids=ids, weights=w, hard_weights=w, mask=mask, label=label)


class Mux:
    """What every mux needs: the channel geometry and the matrix layout.

    A mux's matrix has ``chan`` input channels and ``chan`` output channels.
    A *spatial* mux appends the spatial axes after them.
    """

    SPATIAL = False

    def _init_geometry(self):
        """Set the channel/spatial geometry from the op's grid.

        The op carries its grid as ``self.shape`` (``[B, C, H, W]`` or
        ``[B, W]``); the channel slot is the hidden width.
        """
        self.chan = self.shape[1] if len(self.shape) >= 3 else 1
        self.spatial_shape = spatial_shape(self.shape)

    @property
    def weight_shape(self):
        """The shape of the mux's weight matrix: ``(n_terms, chan_out, chan_in)``."""
        if self.SPATIAL:
            return (self.n, self.chan, self.chan, *self.spatial_shape)
        return (self.n, self.chan, self.chan)

    def _init_matrix(self, value=0.0001):
        """A matrix of the right shape, filled with ``value``."""
        sign_rand = torch.randn(self.weight_shape)
        sign_rand = (torch.abs(sign_rand) + 1e-8) * torch.sign(sign_rand)
        return nn.Parameter(sign_rand * value)

    def weight_tensor(self) -> torch.Tensor:
        """The mux's weight matrix, as a plain tensor.

        Every mux keeps its matrix in ``self.weights``; this is the one
        place that knows how to find it, so the reporting and the
        checkpointing code does not have to.
        """
        return self.weights.detach()


class TernaryMuxV4(Mux, nn.Module):
    """A signed weight mux: the matrix *is* the mixing coefficient.

    The weights are ``(n_terms, chan, chan)``.  For ``chan == 1`` this is
    the ``(n,)`` vector it always was, and the op's value is the same linear
    combination of terms.
    """

    def __init__(self):
        self._init_geometry()
        self.weights = self._init_matrix(0.0001)

    def term_entropy(self, p):
        flat = p.reshape(p.shape[0], -1)
        return -(flat * torch.log(flat + eps)).sum() / (math.log(p.shape[0] + eps) * flat.shape[1])

    def p(self, working_set, temp=1.0):
        # liveness of each term: (n,) for a plain mux, (n, *spatial) for a spatial one
        field = mag_field(working_set) if self.SPATIAL else None
        m = field if field is not None else mag(working_set)
        self._cached_alive = (m > 1e-10).detach()
        q = self.weights
        return q, q, 0.0

    def channel_report(self, *args, **kwargs):
        # report the matrix term-first; alive already leads with the term axis
        ids, ww, mask = select_channels(self._report_weights(), self._cached_alive)
        return MuxReport(ids=ids, weights=ww, hard_weights=ww, mask=mask, label=__class__.__name__)


class TernaryMuxV4Spatial(TernaryMuxV4):
    """Like :class:`TernaryMuxV4`, but the weights vary over space.

    The weights are ``(n_terms, chan, chan, *spatial)``: one field per
    (term, channel) pair, so the mux can pick a different channel in
    different places.
    """

    SPATIAL = True

    def _init_geometry(self):
        super()._init_geometry()
        # a spatial mux's matrix carries the spatial axes after the channels
        self.spatial_shape = spatial_shape(self.shape)


class ReadoutMux(nn.Module):
    """The read-out: mixes the stack's channels into the output channel(s).

    This is a plain linear layer -- ``w : (chan, chan_out)`` -- over the
    stack's channels.  There is no term axis: the read-out does not mix the
    vocabulary's terms, it mixes the stack's *channels*.

    It is a mux like any other, so it can become spatially varying later
    (feature learning) by giving it the spatial axes: see
    :class:`SpatialReadoutMux`.

    The read-out is not a term-mixing mux -- it has no working set, no
    temperature and no entropy -- so it does not pretend to have one.  It
    carries its matrix and contracts it against the stack directly.
    """

    SPATIAL = False

    def __init__(self, chan, grid, chan_out=1):
        super().__init__()
        self.chan = chan
        self.chan_out = chan_out
        self.spatial_shape = spatial_shape(grid)
        self.weights = nn.Parameter(torch.ones(chan, chan_out) * 0.0001)

    def weight_tensor(self) -> torch.Tensor:
        """The read-out's matrix, as a plain tensor."""
        return self.weights.detach()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Migrate a read-out saved with the old ``(chan, chan, 1)`` shape.

        The old matrix is reduced the way it was *used*: the term axis was
        summed over, so the migrated weight is the term-axis sum of the
        old one.  That is exactly what the old read-out computed for a
        single channel, so an old checkpoint keeps its behaviour.
        """
        key = prefix + "weights"
        old = state_dict.get(key, None)
        if old is not None and tuple(old.shape) != tuple(self.weights.shape):
            state_dict[key] = self._migrate_readout(old)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _migrate_readout(self, old: torch.Tensor) -> torch.Tensor:
        """Reduce an old ``(chan, chan, 1)`` read-out to ``(chan, chan_out)``."""
        if old.dim() == 3:
            old = old.sum(dim=0)          # (in_chan, out_chan)
        else:
            old = old.reshape(old.shape[0], -1)
        want = self.weights.shape
        if old.shape[0] != want[0]:
            old = old[:want[0]].sum(dim=0, keepdim=True).expand(want[0], -1)
        if old.shape[1] != want[1]:
            if old.shape[1] == 1:
                old = old.expand(-1, want[1]).contiguous()
            else:
                old = old[:, :want[1]]
        return old.to(self.weights.dtype)

    def forward(self, stack_in):
        """Mix ``(B, chan, *spatial)`` down to ``(B, chan_out, *spatial)``."""
        w = self.weights
        # the matrix follows the stack's dtype -- ``einsum`` does not
        # promote mixed dtypes the way ``*`` does
        if w.dtype != stack_in.dtype:
            w = w.to(stack_in.dtype)
        nsp = stack_in.dim() - 2
        L = einsum_labels(1, taken="ko")        # the batch axis
        S = einsum_labels(nsp, taken="ko" + L)
        # (C, C_out) x (B, C, *sp) -> (B, C_out, *sp); the channel axis is
        # 'k' on both sides, which is what pairs the rows with the channels
        mixed = torch.einsum(f"ko,{L}k{S}->{L}o{S}", w, stack_in)
        return mixed

    def channel_report(self, *args, **kwargs):
        rest = self.weights.shape[1:]
        ids, ww, mask = select_channels(self.weights.reshape(self.chan, -1), None)
        return MuxReport(
            ids=ids,
            weights=ww.reshape(len(ids), *rest),
            hard_weights=ww.reshape(len(ids), *rest),
            mask=mask,
            label=__class__.__name__,
        )


class SpatialReadoutMux(ReadoutMux):
    """A read-out whose matrix varies over space -- the feature-map read-out.

    The matrix is ``(chan, chan_out, *spatial)``: one value per
    (channel, output, pixel), so the read-out can pick a different channel
    in different places.
    """

    SPATIAL = True

    def __init__(self, chan, grid, chan_out=1):
        super().__init__(chan, grid, chan_out=chan_out)
        self.weights = nn.Parameter(
            torch.ones(chan, self.chan_out, *self.spatial_shape) * 0.0001
        )

    def forward(self, stack_in):
        w = self.weights
        if w.dtype != stack_in.dtype:
            w = w.to(stack_in.dtype)
        nsp = stack_in.dim() - 2
        L = einsum_labels(1, taken="ko")        # the batch axis
        S = einsum_labels(nsp, taken="ko" + L)
        mixed = torch.einsum(f"ko{S},{L}k{S}->{L}o{S}", w, stack_in)
        return mixed
