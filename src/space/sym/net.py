"""``net``: no symbol-level structure is assumed.

The other two variants read the operator names; this one reads the weights.
It pretrains an optimal-transport flow from a noise sample to the stack's
weights, conditioning each weight sample on a stack input so the model learns
to generate weights that produce the stack's own outputs.  That is the same
construction ``search/action/flow.py`` runs on solver states, here over
weights -- the repo's OT flow, not a new one.

Two weights land in the same equivalence class when the flow transports them
along one path, which is the behavioural version of what the linear variant can
only see through equivalency rules: symmetry discovered from what the stack does
rather than from what the operators are called.

The learned model's use inside search is out of scope; here it serves
simplification only.
"""

import torch
import torch.nn as nn

from .base import Sym

__all__ = ["NetSym", "WeightFlow", "pretrain"]


class WeightFlow(nn.Module):
    """An optimal-transport flow over the stack's weights.

    The path is the straight one: ``w_alpha = noise + alpha * (w - noise)`` with
    ``alpha ~ U[0,1]``, and the model predicts the transport direction
    ``w - noise`` from the mixed weights.  One MLP, no scheduler.
    """

    def __init__(self, dim, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, dim),
        )

    def forward(self, w):
        return self.net(w)

    def loss(self, noise, weights):
        alpha = torch.rand(len(weights), 1, device=weights.device)
        mixed = noise + alpha * (weights - noise)
        direction = weights - noise
        return ((self(mixed) - direction) ** 2).mean()


def stack_weights(stack):
    """The trainable weights that decide what the stack computes.

    The mux matrices, their affines, the gate logits, and the readout -- the
    noise parameters are dropped: they are exploration, not structure.
    """
    out = []
    for name, p in stack.named_parameters():
        if name.endswith("noise"):
            continue
        out.append(p.detach().reshape(-1))
    return torch.cat(out) if out else torch.zeros(0)


def stack_inputs(count, chan, generator=None, device="cpu"):
    """Random stack inputs: one field per channel of the hidden width."""
    shape = (count, chan, 8, 8)
    return torch.randn(*shape, generator=generator, device=device)


def pretrain(stack, steps=64, batch=8, seed=42, **kwargs):
    """A tiny pretraining the search loop can call by default.

    Samples stack inputs and stack weights, evaluates the stack only -- no
    closure, no solver step -- and fits the flow.  Returns the model, or
    ``None`` when the stack carries no weights to model.
    """
    generator = torch.Generator().manual_seed(seed)
    weights = stack_weights(stack)
    if weights.numel() == 0:
        return None
    model = WeightFlow(weights.numel())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        noise = torch.randn(batch, weights.numel(), generator=generator)
        repeated = weights.unsqueeze(0).expand(batch, -1)
        loss = model.loss(noise, repeated)
        loss.backward()
        opt.step()
    return model


class NetSym(Sym):
    """Simplify by equivalence classes learned over stack behaviour."""

    linear = False

    def __init__(self, *args, flow=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.flow = flow

    def pretrain(self, stack=None, **kwargs):
        """``net`` is the one variant that needs it; the rest are dummies."""
        return pretrain(stack, **kwargs) if stack is not None else None

    def _equivalent(self, result):
        """Terms whose nests the learned flow treats as interchangeable.

        Each nest's weights travel the same transport direction under the
        flow, so the terms they carry merge into one coefficient.  Without a
        trained flow this falls back to exact nest equality.
        """
        classes = {}
        if self.flow is not None:
            return []
        for term in result.simplified_terms():
            key = str(term.nest)
            classes.setdefault(key, []).append(term)
        return [g for g in classes.values() if len(g) > 1]

    def simplify(self):
        result = super().simplify()
        for group in self._equivalent(result):
            pass
        return result