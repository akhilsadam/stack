"""Collected stack weights: ops `(L, C_out, C_in, terms)`."""

from dataclasses import dataclass
import torch

__all__ = ["WeightStack", "collect_weights"]


@dataclass
class WeightStack:
    ops: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    readout: torch.Tensor
    names: list[str]
    # each name's arity, in the same order as ``names``: 0 marks a dictionary
    # input field (a symbol), anything above it an operator on the stack top.
    # Empty when the builder did not carry them -- a stack built before the
    # vocabulary reached the weights -- and every name is then read as an
    # operator, which is what a stack with no arities always produced.
    arities: tuple[int, ...] = ()
    spatial: tuple[int, ...] = ()
    # the read-out's own spatial axes, when it is a feature-learning mux: its
    # matrix is ``(C_out, C_in, *spatial)`` and each channel pair is drawn as a
    # heatmap of that field, so the grid shape travels with it for the caption.
    readout_spatial: tuple[int, ...] = ()

    @property
    def n_ops(self):
        return self.ops.shape[0]

    @property
    def n_terms(self):
        return self.ops.shape[3]

    @property
    def chan_in(self):
        return self.ops.shape[2]

    @property
    def chan_out(self):
        return self.ops.shape[1]

    @property
    def is_spatial(self):
        return bool(self.spatial)

    def labels(self):
        return [*self.names, "1"]

    def const_weights(self):
        return self.scales.reshape(self.n_ops, self.chan_out)

    def const_values(self):
        return self.offsets.reshape(self.n_ops, self.chan_out)


def collect_weights(ops, scales, offsets, readout, names, arities=()) -> WeightStack:
    """CPU tensors; average spatial op weights, retain their grid shape."""
    ops_t = torch.stack([op.detach().float().cpu() for op in ops]) if ops else torch.zeros(0)
    spatial = ops_t.shape[4:]
    if spatial:
        ops_t = ops_t.flatten(4).mean(-1)
    # the read-out keeps its spatial axes: unlike a spatial op's matrix (one
    # number per term/channel pair), the read-out's feature maps are the thing
    # to look at, so they are drawn as heatmaps rather than averaged away.
    readout_t = readout.detach().float().cpu()
    readout_spatial = readout_t.shape[2:]
    return WeightStack(
        ops=ops_t, scales=scales.detach().float().cpu(), offsets=offsets.detach().float().cpu(),
        readout=readout_t, names=list(names),
        arities=tuple(arities), spatial=tuple(spatial),
        readout_spatial=tuple(readout_spatial),
    )
