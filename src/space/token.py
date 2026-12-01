import math
import random
from enum import IntEnum, auto
from typing import Dict, List, Optional, Sequence, Tuple, Union, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Token(nn.Module):
    """Token definition (by user)."""
    token = "<base>"
    arity = 1
    # the sympy object this token stands for in an equation, or ``None`` when
    # it has no place in one.  ``make_static_token`` derives it from the
    # arity, so ``space/sym`` can read which name is a field and which is an
    # operator straight off the dictionary.
    sympy = None

    def __init__(self):
        super().__init__()

    def forward(self, stack, **kwargs):
        raise NotImplementedError()

    def value(self):
        return None


def sympy_of(name, arity):
    """The sympy object a token of this name and arity is.

    A token of arity 0 is the stack's own input field: it takes no operand, so
    in an equation it stands alone as a symbol -- ``omega``, not
    ``omega(something)``.  A token of any higher arity applies to whatever is
    on the stack top, so there it is a function.

    The split is exactly the arity every token already declares, so a
    simplifier reads which name is which off the dictionary instead of the app
    restating it.  Sympy makes the same distinction visible on what it returns
    -- ``is_Symbol`` / ``is_Function`` -- so the question is never answered
    twice.
    """
    import sympy as sp

    return sp.Symbol(str(name)) if not arity else sp.Function(str(name))


def make_static_token(name, _arity, func):
    class StaticToken(Token):
        token = name.strip()
        arity = _arity
        def __init__(self):
            super().__init__()
            self.forward = func
    StaticToken.sympy = sympy_of(name, _arity)
    return StaticToken



def diverse_gradient(x, grad, eps=1e-8):
    with torch.enable_grad():
        x.requires_grad_(True)
        z = F.normalize(x, dim=-1, eps=eps)
        gram = z @ z.T

        identity = torch.eye(
            x.shape[0],
            device=x.device,
            dtype=x.dtype
        )

        loss = 0.5 * ((gram - identity) ** 2).sum()
        diversity_grad, = torch.autograd.grad(loss, x)

    diversity_grad = diversity_grad * (grad > eps) # disable for non-inputs

    # Remove component parallel to task gradient
    projection = (
        (diversity_grad * grad).sum(dim=-1, keepdim=True)
        / (grad.square().sum(dim=-1, keepdim=True) + eps)
    )

    diversity_grad = diversity_grad - projection * grad

    return grad + 0.1 * diversity_grad

class CVT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x       

    @staticmethod
    def backward(ctx, grad_output):
        x = ctx.saved_tensors[0]
        return diverse_gradient(x.view(x.shape[0], -1), grad_output.view(x.shape[0], -1)).view_as(x)


def make_static_diverse_token(name, _arity, func):
    class StaticToken(Token):
        token = name.strip()
        arity = _arity
        def __init__(self):
            super().__init__()
            # args are stack [Nstack B CHW], **kwargs
            self.func = func
        def forward(self, tensor, *args, **kwargs):
            return func(CVT.apply(tensor), *args, **kwargs)     
    return StaticToken

class UNK(Token):
    token = "<unk>"
    arity = 1
    def __init__(self):
        super().__init__()

    def forward(self, stack, **kwargs):
        return stack[-1]
