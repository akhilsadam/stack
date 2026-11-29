"""The parked muxes: the ones that carried more than one weight matrix.

These are not in the live path -- nothing imports them, and the config's
``param:`` key does not select them.  They are kept because they are the
history of how the mux family evolved, and because the ideas in them (a
probabilistic mix, a straight-through quantisation) may come back.

What they had that the live muxes do not:

* ``SoftmaxMux`` / ``SigmoidMux`` carried a single ``term_logits`` matrix
  whose softmax/sigmoid *was* the weight.
* ``TernaryMuxV3`` carried two matrices: ``weights`` (the continuous
  coefficient) and ``term_logits`` (which drove a straight-through sigmoid
  gate -- the probability of keeping the quantised value).

If a probability is wanted again, it should be **derived from
``self.weights``** rather than kept as a second matrix: one weight matrix
per mux is the rule the live muxes follow.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from space.util import eps
from space.report import MuxReport, select_channels

from .mag import alive_mask
from .stage import Identity
from .gate import SigmoidGate

__all__ = [
    "SoftmaxMux",
    "SigmoidMux",
    "TernaryMuxV3",
    "OpParamV0",
    "OpParamV1",
    "OpParamV2",
]


def _simplex_report(p, hp, label):
    """Report of a probabilistic mux: the terms that carry real probability."""
    ids = torch.where(p.amax(dim=tuple(range(1, p.dim()))) > 0.1)[0]
    return MuxReport(
        ids=ids.tolist(),
        weights=p[ids],
        probs=p[ids],
        hard_weights=hp[ids],
        label=label,
    )


class _OldMux(nn.Module):
    """The geometry the parked muxes need: the term count and the channels.

    The live mux family gets this from ``Mux``; the parked ones set it up
    themselves, since they are not part of that family any more.
    """

    def _init_geometry(self):
        self.n = len(self.tokens)
        self.chan = self.shape[1] if len(self.shape) >= 3 else 1
        grid = tuple(self.shape)
        self.spatial_shape = grid[2:] if len(grid) >= 3 else grid[1:]


class SoftmaxMux(_OldMux):
    """A probabilistic mux: a softmax over terms, per output channel.

    The logits are ``(n_terms, chan, chan)``; the softmax runs over the
    *term* axis (``dim=0``), independently for every input/output channel
    pair, so each column of the matrix is a probability distribution over
    the terms.
    """

    def __init__(self):
        self._init_geometry()
        self.term_logits = nn.Parameter(0.1 * torch.rand((self.n, self.chan, self.chan)))
        if self.token_id >= 0:
            self.term_logits.data.fill_(0.0)
            self.term_logits.data[self.token_id] = 1.0

    def term_entropy(self, p):
        flat = p.reshape(p.shape[0], -1)
        return -(flat * torch.log(flat + eps)).sum() / (math.log(p.shape[0] + eps) * flat.shape[1])

    def p(self, working_set, temp=1.0):
        logits = self.term_logits / temp
        p = F.softmax(logits, dim=0)
        hp = F.softmax(logits / 1e-5, dim=0)

        entropy = self.term_entropy(p)
        self._cached_p = p.detach()
        self._cached_hp = hp.detach()
        return p, hp, entropy

    def channel_report(self, *args, **kwargs):
        return _simplex_report(self._cached_p, self._cached_hp, __class__.__name__)


class SigmoidMux(_OldMux):
    """A probabilistic mux: a sigmoid over terms, normalised per channel."""

    def __init__(self):
        self._init_geometry()
        self.term_logits = nn.Parameter(0.1 * (torch.rand((self.n, self.chan, self.chan)) - 0.5))
        if self.token_id >= 0:
            self.term_logits.data.fill_(0.0)
            self.term_logits.data[self.token_id] = 1.0

    def term_entropy(self, p):
        flat = p.reshape(p.shape[0], -1)
        return -(flat * torch.log(flat + eps)).sum() / (math.log(p.shape[0] + eps) * flat.shape[1])

    def p(self, working_set, temp=1.0):
        logits = self.term_logits * 0.001 / temp
        p = torch.sigmoid(logits)
        p = p / p.sum(dim=0, keepdim=True)

        hp = torch.sigmoid(logits / 1e-5)
        hp = hp / hp.sum(dim=0, keepdim=True)

        entropy = self.term_entropy(p)
        self._cached_p = p.detach()
        self._cached_hp = hp.detach()
        return p, hp, entropy

    def channel_report(self, *args, **kwargs):
        return _simplex_report(self._cached_p, self._cached_hp, __class__.__name__)


class TernaryMuxV3(_OldMux):
    """A signed weight mux with a quantisation (straight-through) step.

    Two matrices: ``weights`` is the continuous coefficient, ``term_logits``
    drives the straight-through probability of keeping the quantised value.
    """

    def __init__(self):
        self._init_geometry()
        self.term_logits = nn.Parameter(torch.zeros((self.n, self.chan, self.chan)))
        self.weights = nn.Parameter(torch.ones((self.n, self.chan, self.chan)) * 0.1)

    def term_entropy(self, p):
        flat = p.reshape(p.shape[0], -1)
        return -(flat * torch.log(flat + eps)).sum() / (math.log(p.shape[0] + eps) * flat.shape[1])

    def quantize(self, w, p):
        # https://arxiv.org/pdf/2402.17764
        # (mod) BitNet b1.58
        y = min(w.abs().mean(), 1e-8)
        w_q = w / y
        w_q = w_q + p * (torch.round(w_q) - w_q).detach()
        w_q = w_q * y
        w_q = w_q + p * (torch.clamp(w_q, -1.0, 1.0) - w_q).detach()

        return w_q

    def p(self, working_set, temp=1.0):
        self._cached_alive = alive_mask(working_set, 0.01, spatial=False).detach()

        prob = torch.sigmoid(self.term_logits * 0.001 / temp - 10)
        self._cached_prob = prob.detach()
        q = self.quantize(self.weights, prob)

        a = q
        ha = q
        entropy = 0.0
        return a, ha, entropy

    def channel_report(self, *args, **kwargs):
        ids, weights, mask = select_channels(self.weights, self._cached_alive)
        return MuxReport(
            ids=ids,
            weights=weights,
            probs=self._cached_prob[ids],
            hard_weights=self.quantize(self.weights, 0.0)[ids],
            mask=mask,
            label=__class__.__name__,
        )


# v0, has muxing competition during training
class OpParamV0(SoftmaxMux, Identity, SigmoidGate):
    def __init__(self):
        SoftmaxMux.__init__(self)   # muxing parameters
        Identity.__init__(self)      # blank
        SigmoidGate.__init__(self)   # gate parameters


class OpParamV1(SigmoidMux, Identity, SigmoidGate):
    def __init__(self):
        SigmoidMux.__init__(self)   # muxing parameters
        Identity.__init__(self)      # blank
        SigmoidGate.__init__(self)   # gate parameters


class OpParamV2(TernaryMuxV3, Identity, SigmoidGate):
    def __init__(self):
        TernaryMuxV3.__init__(self)  # muxing parameters
        Identity.__init__(self)      # blank
        SigmoidGate.__init__(self)   # gate parameters
