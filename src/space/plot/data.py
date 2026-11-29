"""The stack's weights, gathered into one object.

One op computes, per batch element and pixel::

    out[o] = sum_k sum_t  W[o, k, t] * term[t, k]   +   scale[o] * offset

``t`` is the *term* axis (the vocabulary, trailing), ``o`` the out-channel,
``k`` the in-channel.  The matrix is ``(C_out, C_in, n_terms)`` -- outputs
first, inputs second, terms last, matching the terms' own trailing axis.

The constant ``1`` is the affine: its *value* is the affine's shift and its
*weight* is the affine's scale, so it joins the same sum as everything else.

The constant is **not** a row of ``W``: it has no input channel, and its
weight and value belong to the *layer* rather than to a term -- every op
carries its own affine.  So it travels beside the ops' matrices, as
``scales`` and ``offsets``, and the plots add it back as a row of its own.
"""

from dataclasses import dataclass
from typing import List, Sequence

import torch

__all__ = ["WeightStack", "collect_weights"]


@dataclass
class WeightStack:
    """Everything the weight plots need, in one place.

    ``ops``      ``(n_ops, C_out, C_in, n_terms)`` -- every op's mux matrix,
                 terms trailing.  A spatial mux's spatial axes are averaged
                 away at collection time, so ``ops`` is always 4-D here.
    ``scales``   ``(n_ops, chan_out)`` -- the affine's scale, the constant
                 term's weight.
    ``offsets``  ``(n_ops, chan_out)`` -- the affine's shift, the constant
                 term's value.  The affine is per channel, so this is per
                 channel too -- one shift per output channel.
    ``readout``  ``(C_out, C_in)`` -- the read-out's own matrix (raw: a
                 spatial read-out keeps its spatial axes; the plot (may) average
                 them).  It is kept apart because it mixes the stack's
                 *channels*, not terms.
    ``names``    the vocabulary, in term order.
    ``spatial``  the spatial axes the mux's weights varied over, empty for
                 a plain mux.  When it is not empty, ``ops`` holds the
                 *mean* over those axes, and the plots say so on the
                 figure -- a cell is then the average weight, not the
                 weight at any one place.
    """

    ops: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    readout: torch.Tensor
    names: List[str]
    spatial: Sequence[int] = ()

    @property
    def n_ops(self) -> int:
        return int(self.ops.shape[0])

    @property
    def n_terms(self) -> int:
        """The number of vocabulary terms (the constant is not counted)."""
        return int(self.ops.shape[3])

    @property
    def chan_in(self) -> int:
        return int(self.ops.shape[2])

    @property
    def chan_out(self) -> int:
        return int(self.ops.shape[1])

    @property
    def is_spatial(self) -> bool:
        """A spatial mux's weights varied over space.

        The spatial axes are averaged away when the weights are collected,
        so this cannot be read off ``ops``' shape -- it is recorded then.
        """
        return len(self.spatial) > 0

    def labels(self) -> List[str]:
        """The term labels, the constant included."""
        return list(self.names) + ["1"]

    def const_weights(self) -> torch.Tensor:
        """The constant's weight, the affine's scale: ``(n_ops, chan_out)``."""
        return self.scales.reshape(self.n_ops, self.chan_out)

    def const_values(self) -> torch.Tensor:
        """The constant's value, the affine's shift: ``(n_ops, chan_out)``."""
        return self.offsets.reshape(self.n_ops, self.chan_out)


def collect_weights(
    ops: Sequence[torch.Tensor],
    scales: torch.Tensor,
    offsets: torch.Tensor,
    readout: torch.Tensor,
    names: Sequence[str],
) -> WeightStack:
    """Gather the stack's weights into one :class:`WeightStack`.

    ``ops`` is a sequence of per-op matrices, each ``(C_out, C_in, n_terms)``
    (plus the spatial axes for a spatial mux).  ``scales`` is
    the affine's scale, ``(n_ops, chan_out)``, and ``offsets`` its shift,
    ``(n_ops, chan_out)`` -- between them they are the constant term, and
    both are per channel, because that is what the affine holds.

    A spatial mux's matrix carries its spatial axes: the weight varies
    from place to place.  The weight maps are maps of the *stack's*
    weights, so a single number per cell is what they can show -- the
    mean over space.  The spatial shape is recorded on the result so the
    plots can say that this is what they did, rather than leaving the
    reader to assume the weight is the same everywhere.
    """
    mats = [op.detach().to(torch.float32).cpu() for op in ops]
    if mats:
        ops_t = torch.stack(mats)
    else:
        ops_t = torch.zeros(0)

    scales = scales.detach().to(torch.float32).cpu()
    offsets = offsets.detach().to(torch.float32).cpu()

    # a spatial mux's matrix carries its spatial axes; they are averaged
    # away for the weight maps (these are maps of the stack's weights, not
    # of one op's field)
    spatial = ()
    if ops_t.dim() > 4:
        spatial = tuple(int(s) for s in ops_t.shape[4:])
        ops_t = ops_t.reshape(ops_t.shape[0], ops_t.shape[1], ops_t.shape[2],
                              ops_t.shape[3], -1).mean(dim=-1)

    return WeightStack(
        ops=ops_t,
        scales=scales,
        offsets=offsets,
        readout=readout.detach().to(torch.float32).cpu(),
        names=list(names),
        spatial=spatial,
    )
