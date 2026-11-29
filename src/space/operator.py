import math
import random
from enum import IntEnum, auto
from typing import Dict, List, Optional, Sequence, Tuple, Union, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .util import *
from .token import Token
from .param import OpParamV3 as OpParam
from .param.affine import *
from .report import OpReport

@dataclass(eq=False)
class OpArg:
    tokens: List[Token]
    arity: List[int]
    token_id: int = -1
    token_init: Optional[Token] = None
    gate_init: float = 1.0
    shape: tuple = (120,)
    max_seq_len: int = 12
    _seq_id: int = 0

    def __post_init__(self):
        self.L = self.max_seq_len
        self.m = len(self.tokens)

class OpRep(nn.Module):
    def __init__(self):

        self.n = len(self.tokens)
        ops = [tok() for tok in self.tokens] # default initialization
        # the token instance lives in the module registry (``nn.Module``
        # claims ``token_init`` for itself), so read it from there
        token_init = self._modules.get("token_init")
        if self.token_id >= 0 and token_init is not None:
            ops[self.token_id] = token_init

        self.ops = nn.ModuleList(ops)

        # implicit representation if needed

    def working_set(self, stack, **kwargs):
        # Nstack B CHW Op
        items = [op(stack, **kwargs) for i, op in enumerate(self.ops)]
        # print([i.shape for i in items])

        # The terms carry the grid's shape, ``(B, C, *spatial)``.  A term
        # that reads the fixed inputs (q, psi, ...) has one channel; a term
        # that reads the stack has all of them.  The channel axis is the
        # second one, right after the batch.
        #
        # A term of a 1D app has no channel axis at all -- it is
        # ``(B, *spatial)`` -- so the channel slot is inserted for it.
        nsp = len(self.spatial_shape)
        items = [
            t if t.dim() == nsp + 2 else t.unsqueeze(1)
            for t in items
        ]

        # the terms may still disagree on the channel count, so the widest
        # one sets the shape and the others are broadcast into it
        target = torch.broadcast_shapes(*[t.shape for t in items])
        items = [t.broadcast_to(target) for t in items]

        working_set = torch.stack(
            items,
            dim=-1,
        ) # B CHW, op

        # pad the channel axis up to `chan` so the mux matrix always has
        # matching in/out channels and one contraction covers every term
        chan = self.chan
        have = working_set.shape[1]
        if have < chan:
            reps = [1] * working_set.dim()
            reps[1] = chan
            working_set = working_set.repeat(*reps)
        return working_set


class OpStack(nn.Module):
    def __init__(self, **kwargs):
        # the hidden width: `shape` is the grid [B, C, H, W]
        self.chan = self.shape[1] if len(self.shape) >= 3 else 1
        self.affine = MuxAffine(chan=self.chan)
        # self.affine = MuxAffineLN()
        # self.ln = LN()

        self.noise = nn.Parameter(torch.randn(self.shape))

    def read(self, stack, depth):
        # stack depth, C, H, W
        if depth == 0:
            return stack[1:]
        elif depth == 1:
            return stack[:-1]        
        else:
            fill = torch.ones_like(stack[0])[None,...].expand(abs(depth-1), *stack[0].shape)
            return torch.cat([fill, stack[:-depth]], dim=0)

    def process_stack(self, stack, **kwargs):
        # stack depth, CHW tensor, op

        # if stack.dim() == 1: # not init
        #     stack = torch.ones((stack.shape[0], *working_set.shape[:-1]), device=stack.device, dtype=stack.dtype)

        working_set = self.working_set(stack, **kwargs)

        # print(working_set.shape)

        return stack, working_set

    def compute_arity(self, p):
        p = p.abs()
        p = p / p.sum()
        return torch.sum(p * torch.tensor(self.arity, device = p.device), dim=-1)

    def stack(self, working_set, memory):
        return torch.cat([memory, working_set[None,...]], dim=0) # depth, BCHW

    @staticmethod
    def _align(p, out):
        """Put the mux matrix and the terms in the same dtype.

        ``einsum`` -- unlike ``*`` -- does not promote mixed dtypes, it
        insists on a match.  The terms can be wider than the parameters
        (the qg evaluator works in float64), so the matrix follows the
        terms' dtype, which is also the dtype the result has to have.
        """
        if p.dtype != out.dtype:
            p = p.to(out.dtype)
        return p

    @staticmethod
    def _labels(count, taken=()):
        """``count`` distinct einsum subscripts, skipping the taken ones."""
        return einsum_labels(count, taken=taken)

    def _mix(self, p, out):
        """Mix a set of terms against the mux's weight matrix.

        ``p``    the mux matrix, ``(n_terms, chan_out, chan_in)`` (plus the
                 spatial axes for a spatial mux)
        ``out``  the terms, ``(*lead, chan_in, *spatial, n_terms)``

        The result is ``(*lead, chan_out, *spatial)``.  For ``chan == 1``
        this is the linear combination of terms the machine has always done
        -- the same contraction with a ``(n, 1, 1)`` matrix.

        Everything is ``NCHW`` (the term axis trails), and einsum names the
        axes wherever they lie -- so nothing has to be moved.
        """
        p = self._align(p, out)
        nsp = len(self.spatial_shape)
        nlead = out.dim() - 2 - nsp         # the leading axes
        # distinct letters for every axis: t/k/o are the term and channel
        # axes, the leading and spatial axes get letters of their own
        L = self._labels(nlead, taken="tko")
        S = self._labels(nsp, taken="tko" + L)
        # the matrix is (t, o, k): the out-channel axis leads it, so the
        # in-channel contraction happens inside einsum and the result is
        # already (*lead, chan_out, *spatial)
        if p.dim() == 3:
            mixed = torch.einsum(f"tok,{L}k{S}t->{L}o{S}", p, out)
        else:
            mixed = torch.einsum(f"tok{S},{L}k{S}t->{L}o{S}", p, out)
        return mixed

    def _STE_select(self, p, hp, out, hardness):
        """The straight-through mix: soft value, sharpened towards hard."""
        soft_item = self._mix(p, out)
        hard_item = self._mix(hp, out)
        next_item = soft_item + hardness * (hard_item - soft_item).detach()
        return next_item

    def forward(self, stack, temp=1.0, gate_temp=1.0, hardness=0.0, **kwargs):

        stack = self.preprocess(stack, hardness)
        stack, working_set = self.process_stack(stack, **kwargs) # read and process

        p, hp, term_entropy = self.p(working_set, temp)

        # print('PC', p, self.cache.magnitudes)

        # working_set = self.ln(working_set)

        working_set = self._STE_select(p, hp, working_set, hardness) # select from working set
        # arity = self.compute_arity(p)    print(working_set.shape)

        working_set = self.affine(working_set, hardness) # linear layer

        # noise = self.noise
        # noise = (torch.randn_like(self.noise)) * noise
        # working_set = working_set #+ (1 - hardness) * noise * temp
        # term_entropy = term_entropy + (self.noise).pow(2).sum()

        working_set = self.postprocess(working_set, hardness)
        # the stack keeps its slots; the op's value goes on top
        memory = self.read(stack, 1)

        stack = self.stack(working_set, memory) # write back to stack

        gate_entropy = 0.0
        return stack, term_entropy, gate_entropy, p

    def report(self, temp=1.0, gate_temp=1.0):
        return OpReport.collect(
            index=-1,
            reports=[
                self.channel_report(temp=temp),
                # self.ln.report(temp=temp),
                self.affine.report(temp=temp),
                # self.gate_report(gate_temp),
            ],
        )

def Operator(operator_bases):
    class OperatorTemplate(OpArg, *operator_bases, OpStack):
        def __init__(self, init: Dict, **kwargs):
            nn.Module.__init__(self)
            OpArg.__init__(self, **init)
            for cls in operator_bases:
                cls.__init__(self)
            OpStack.__init__(self, **kwargs)

    return OperatorTemplate