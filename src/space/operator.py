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
    _mux_type: str = "chan"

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
        items = [op(stack, **kwargs) for i, op in enumerate(self.ops)]

        # each term -> (B, C, *spatial): a 1D app's term gets a channel slot
        nsp = len(self.spatial_shape)
        items = [
            t if t.dim() == nsp + 2 else t.unsqueeze(1)
            for t in items
        ]

        # broadcast every term to the widest channel count
        # print('shli', [t.shape for t in items])
        target = torch.broadcast_shapes(*[t.shape for t in items])
        items = [t.broadcast_to(target) for t in items]

        # stack -> (B, C, *spatial, n_terms): the term axis trails
        working_set = torch.stack(items, dim=-1)

        # pad channels up to `chan` so one contraction covers every term
        if self._mux_type == "act":
            if working_set.shape[1] == 1:
                working_set = working_set.expand(-1, self.chan, *([-1] * (working_set.dim() - 2)))
        elif self._mux_type == "chan":
            chan = self.chan
            have = working_set.shape[1]
            if have < chan:
                reps = [1] * working_set.dim()
                reps[1] = chan
                working_set = working_set.repeat(*reps)
        return working_set


class OpMux:
    @staticmethod
    def _align(p, out):
        if p.dtype != out.dtype:
            p = p.to(out.dtype)
        return p

    @staticmethod
    def _labels(count, taken=()):
        return einsum_labels(count, taken=taken)

    def _chan_mix(self, p, out):
        p = self._align(p, out)
        nsp = len(self.spatial_shape)
        nlead = out.dim() - 2 - nsp
        L = self._labels(nlead, taken="tko")
        S = self._labels(nsp, taken="tko" + L)
        W = "okt" + (S if p.dim() > 3 else "")
        return torch.einsum(f"{W},{L}k{S}t->{L}o{S}", p, out)

    def _act_mix(self, p, out):
        p = self._align(p, out)
        nsp = len(self.spatial_shape)
        nlead = out.dim() - 2 - nsp
        L = self._labels(nlead, taken="tko")
        S = self._labels(nsp, taken="tko" + L)
        W = "ok" + (S if p.dim() > 3 else "")
        p = p.flatten(1, 2) if p.dim() > 3 else p.reshape(p.shape[0], -1)
        out = out.movedim(-1, 1).flatten(1, 2)
        return torch.einsum(f"{W},{L}k{S}->{L}o{S}", p, out)

    def _mix(self, p, out):
        return getattr(self, f"_{self._mux_type}_mix")(p, out)

    def _STE_select(self, p, hp, out, hardness):
        soft_item = self._mix(p, out)
        hard_item = self._mix(hp, out)
        next_item = soft_item + hardness * (hard_item - soft_item).detach()
        return next_item


class OpStack(nn.Module):
    def __init__(self, **kwargs):
        self.affine = MuxAffine(chan=1 if self._mux_type == 'act' else self.chan)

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
        # print('ps', stack.shape)
        working_set = self.working_set(stack, **kwargs)

        # print(working_set.shape)

        return stack, working_set

    def compute_arity(self, p):
        p = p.abs()
        p = p / p.sum()
        return torch.sum(p * torch.tensor(self.arity, device = p.device), dim=-1)

    def stack(self, working_set, memory):
        # print('stack:', memory.shape, working_set.shape)
        if memory.shape[1] != working_set.shape[0]:
            reps = [1,] * len(memory.shape)
            reps[1] = working_set.shape[0] // memory.shape[1]
            memory = memory.repeat(reps)
            # cheap workaround for initialization when batch size is modified elsewhere
            # TODO cleanup later

        return torch.cat([memory, working_set[None,...]], dim=0) # depth, BCHW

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