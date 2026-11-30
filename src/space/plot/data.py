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
    spatial: tuple[int, ...] = ()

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


def collect_weights(ops, scales, offsets, readout, names) -> WeightStack:
    """CPU tensors; average spatial op weights, retain their grid shape."""
    ops_t = torch.stack([op.detach().float().cpu() for op in ops]) if ops else torch.zeros(0)
    spatial = ops_t.shape[4:]
    if spatial:
        ops_t = ops_t.flatten(4).mean(-1)
    return WeightStack(
        ops=ops_t, scales=scales.detach().float().cpu(), offsets=offsets.detach().float().cpu(),
        readout=readout.detach().float().cpu(), names=list(names), spatial=tuple(spatial),
    )
