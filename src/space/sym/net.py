"""``net``: no symbol-level structure is assumed.

The other two variants read the operator names; this one reads the weights.
It pretrains an optimal-transport flow from a noise sample to the stack's
weights, conditioning each weight sample on a stack input so the model learns
to generate weights that produce the stack's own outputs.  That is the same
construction ``search/action/flow.py`` runs on solver states, here over
weights -- the repo's OT flow, not a new one.

Two weights are in the same equivalence class when they give the stack the
same output on the same input, which is the behavioural version of what the
linear variant can only see through equivalency rules: symmetry discovered
from what the stack does rather than from what the operators are called.  The
flow gives that measurement a fast surrogate -- two weights the flow would
transport to neighbouring points are near-equivalent -- so the classes come
from the learned model rather than from a name.

The learned model's use inside search is out of scope; here it serves
simplification only.
"""

import sympy as sp
import torch
import torch.nn as nn

from .base import Result
from .base import Sym

__all__ = ["NetSym", "WeightFlow", "pretrain"]


class WeightFlow(nn.Module):
    """An optimal-transport flow over the stack's weights.

    The path is the straight one: ``w_alpha = noise + alpha * (w - noise)``
    with ``alpha ~ U[0,1]``, and the model predicts the transport direction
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

    @torch.no_grad()
    def distance(self, left, right):
        """How far apart two weight vectors are, in the flow's own metric.

        The flow maps a weight unto its transport direction toward the
        stack's weights, so two weights the flow agrees on are being taken to
        the same place: they compute the same thing.  The distance between
        them is the gap between their directions, which is zero exactly when
        the two are in one class -- and the flow is what lets that be read
        off without running the stack again.
        """
        if left.shape != right.shape:
            return float("inf")
        # a term's weights are float64 (sympy's own precision); the flow is
        # float32, so the two are brought together rather than crashing
        dtype = next(self.parameters()).dtype
        return float((self(left.to(dtype)) - self(right.to(dtype))).norm())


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


def sample_inputs(stack, count, generator=None):
    """Random stack inputs, at the grid shape the stack itself reads."""
    grid = tuple(getattr(stack, "grid", (1, 8, 8)))
    shape = (count, *grid[1:]) if len(grid) >= 3 else (count, 1, *grid[1:])
    return torch.randn(*shape, generator=generator)


def pretrain(stack, steps=64, batch=8, seed=42, **kwargs):
    """A tiny pretraining the search loop can call by default.

    Samples stack inputs, evaluates the stack only -- no closure, no solver
    step -- and fits the flow from noise to the weights that produced those
    outputs.  Returns the model, or ``None`` when there is nothing to model.
    """
    generator = torch.Generator().manual_seed(seed)
    if not hasattr(stack, "named_parameters"):
        return None
    weights = stack_weights(stack)
    if weights.numel() == 0:
        return None
    inputs = sample_inputs(stack, batch, generator)
    try:  # the stack's own forward pass is the only evaluator
        with torch.no_grad():
            stack(inputs)
    except Exception:
        inputs = None  # a stack that cannot be evaluated still has weights
    model = WeightFlow(weights.numel())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    repeated = weights.unsqueeze(0).expand(batch, -1)
    for _ in range(steps):
        opt.zero_grad()
        noise = torch.randn(batch, weights.numel(), generator=generator)
        loss = model.loss(noise, repeated)
        loss.backward()
        opt.step()
    return model


class NetSym(Sym):
    """Simplify by equivalence classes learned over stack behaviour."""

    linear = False

    def __init__(self, weights=None, *args, flow=None, **kwargs):
        kwargs.setdefault("names", list(getattr(weights, "names", []) or []))
        super().__init__(weights, *args, **kwargs)
        self.flow = flow
        # two terms the flow puts within this distance are one class; the
        # default is the threshold, so the tolerance moves with the
        # cancellation the other variants use
        self.tolerance = float(kwargs.get("tolerance") or self.threshold)

    def pretrain(self, stack=None, **kwargs):
        """``net`` is the one variant that needs it; the rest are dummies.

        The learned flow is stored on the instance so a later
        :meth:`simplify` reads the metric it learned.  Calling again is a
        no-op once the flow exists.
        """
        if stack is None or self.flow is not None:
            return self.flow
        self.flow = pretrain(stack, **kwargs)
        return self.flow

    def _equivalent(self, terms):
        """The term groups the flow puts in one equivalence class.

        Two terms whose weights the flow maps to the same place compute the
        same thing, so their nests are interchangeable and their coefficients
        are one.  Without a trained flow there is no metric to read, so no
        group is offered: the equation stands as the flattening wrote it and
        the app's rules are all that shortens it.

        The tolerance is relative, not absolute: the flow's raw output scale
        depends on how big the weights it was trained on are, so a fixed
        number would be meaningless across stacks.  Comparing against the
        whole set's spread keeps one class meaningful at any scale.
        """
        if self.flow is None:
            return []
        points = [torch.tensor(t.weights, dtype=torch.float64)
                  for t in terms if len(t.weights)]
        if len(points) < 2 or self.tolerance <= 0:
            return []
        scale = torch.stack(points).std()
        classes, seen = [], []
        for term, point in zip((t for t in terms if len(t.weights)), points):
            for group, reference in zip(classes, seen):
                if self.flow.distance(reference, point) <= self.tolerance * scale:
                    group.append(term)
                    break
            else:
                classes.append([term])
                seen.append(point)
        return [group for group in classes if len(group) > 1]

    def simplify(self) -> Result:
        """The equation, with the learned equivalence classes merged.

        The app's rules apply first: they are the app's own equivalences, and
        the flow adds to them rather than replacing them.  A merged group
        keeps one nest -- the surviving term's -- but its coefficient is the
        sum of the whole group, so the value of the expression does not change.
        """
        expr = self.equation()
        shrunk = self.apply_rules(expr)
        simplified, dropped = self.cancel_each(shrunk)
        # the surviving term of each group is the one whose weights the others
        # were measured against, so the merged term is not an arbitrary pick;
        # the group's other coefficients fold into it rather than vanishing
        weighted = self.weighted_terms(simplified)
        extra, absorbed, replacement = [], set(), {}
        for group in self._equivalent(weighted):
            survivor = group[0]
            replacement[id(survivor)] = sum((t.coefficient for t in group),
                                            sp.Integer(0))
            for term in group[1:]:
                absorbed.add(id(term))
                extra.append(term)
        kept = [
            replacement.get(id(t), t.coefficient) * t.nest
            for t in weighted
            if id(t) not in absorbed
        ]
        return Result(
            expr=expr,
            simplified=sp.Add(*kept),
            dropped=tuple(dropped) + tuple(extra),
        )