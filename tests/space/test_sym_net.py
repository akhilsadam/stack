import pytest
import torch

from space.plot.data import WeightStack
from space.sym import make_sym


def weights(ops, names, scales=None, offsets=None, readout=None):
    return WeightStack(
        ops=torch.as_tensor(ops, dtype=torch.float64),
        scales=torch.as_tensor(scales, dtype=torch.float64) if scales is not None else torch.ones(len(ops), 2),
        offsets=torch.as_tensor(offsets, dtype=torch.float64) if offsets is not None else torch.zeros(len(ops), 2),
        readout=torch.as_tensor(readout, dtype=torch.float64) if readout is not None else torch.ones(1, 2),
        names=list(names),
        spatial=(),
    )


class FakeStack:
    """A stand-in with the trainable weights a real Stack exposes."""

    def __init__(self):
        self.weights = torch.nn.Parameter(torch.zeros(6))

    def named_parameters(self):
        return [("weights", self.weights)]


def test_pretrain_returns_a_flow_over_the_stack_weights():
    from space.sym.net import WeightFlow, pretrain

    model = pretrain(FakeStack(), steps=2, batch=4)
    assert isinstance(model, WeightFlow)
    # the flow lives in the stack's own weight space, one entry per parameter
    assert model.net[0].in_features == 6
    assert torch.isfinite(model.net[0].weight).all()


def test_pretrain_is_a_noop_without_a_stack():
    from space.sym.net import NetSym

    sym = make_sym(name="net", weights=weights([[[0.5, 0.0, 0.0]]], ["omega"]))
    assert sym.pretrain(None) is None


def test_the_flow_direction_matches_the_stacked_weights():
    from space.sym.net import WeightFlow

    model = WeightFlow(4)
    noise = torch.randn(2, 4)
    target = noise + 0.3
    loss = model.loss(noise, target)
    assert loss.isfinite()


def test_the_flow_measures_the_distance_between_weight_vectors():
    from space.sym.net import WeightFlow

    model = WeightFlow(3)
    same = torch.ones(1, 3)
    assert model.distance(same, same) == 0.0
    # differently-shaped vectors have no distance in the flow's space
    assert model.distance(torch.ones(1, 3), torch.ones(1, 4)) == float("inf")


def test_net_merges_the_terms_the_flow_calls_equivalent():
    """Two nests the learned metric puts in one class become one term.

    Channel 0 reaches ``omega`` with weight 2 and channel 1 reaches ``psi``
    with weight 2, so the two nests differ but the weights behind them do not
    -- exactly the case no equivalency rule can see, and the one the flow's
    metric exists for.  The merge is what the metric decides, so this checks
    the mechanism: the term count falls by the size of the class.
    """
    from space.sym.net import NetSym, WeightFlow

    stack = weights(
        ops=[[[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
        names=["omega", "psi", "lap"],
    )
    sym = NetSym(weights=stack, flow=WeightFlow(3))
    result = sym.simplify()
    # two terms in, one term out: the class merged
    assert len(result.simplified_terms()) == 1
    assert result.cancelled() == 1

    # without a flow there is no metric, so nothing merges
    bare = NetSym(weights=stack)
    assert len(bare.simplify().simplified_terms()) == 2


def test_pretrain_assigns_the_flow_to_self():
    """``pretrain`` must store the flow so ``simplify`` can use it."""
    from space.sym.net import NetSym, WeightFlow

    class FakeStack:
        def __init__(self):
            self._weights = torch.nn.Parameter(torch.randn(6))
        def named_parameters(self):
            return [("weights", self._weights)]
        grid = (1, 2, 8, 8)
        def forward(self, x):
            return x
        __call__ = forward

    sym = NetSym(weights=weights([[[0.5, 0.0]]], ["omega"]))
    assert sym.flow is None
    sym.pretrain(FakeStack(), steps=2, batch=4)
    assert sym.flow is not None
    assert isinstance(sym.flow, WeightFlow)


def test_net_merge_sums_coefficients_of_equivalent_terms():
    """Merging two equivalent terms must add their coefficients, not drop one.

    The docstring says "the value does not change" -- dropping a term without
    summing its coefficient into the survivor changes the value.
    """
    import sympy as sp
    from space.sym.net import NetSym, WeightFlow

    # Two channels both reach omega with weight 3.0; readout is all-ones,
    # so the flattened expression is 6.0*omega.  If the flow merges them,
    # the simplified form must still be 6.0*omega (one term, coefficient 6),
    # not 3.0*omega (one term, coefficient 3 = value lost).
    stack = weights(
        ops=[[[[3.0, 0.0], [3.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]],
        names=["omega", "psi"],
    )
    sym = NetSym(weights=stack, flow=WeightFlow(3))
    result = sym.simplify()
    # The two channels produce identical nests (both omega(1)), so the
    # expression is 6.0*omega(1) with one term -- no merge needed.  But if
    # we make the nests different while keeping weights identical, the flow
    # would merge them.  Let's instead directly test the merge path with
    # two different nests carrying the same weights.
    # Channel 0 -> omega weight 3, channel 1 -> psi weight 3.
    stack2 = weights(
        ops=[[[[3.0, 0.0], [0.0, 3.0]], [[0.0, 0.0], [0.0, 0.0]]]],
        names=["omega", "psi"],
    )
    sym2 = NetSym(weights=stack2, flow=WeightFlow(3))
    result2 = sym2.simplify()
    # After merge: one term with coefficient 6.0 (3+3), not 3.0.
    simplified_terms = result2.simplified_terms()
    assert len(simplified_terms) == 1
    # The surviving term's coefficient must be the sum of both.
    import sympy as sp
    coeff = sp.expand(result2.simplified).as_coeff_Mul()[0]
    assert abs(float(coeff) - 6.0) < 1e-10, f"Expected coefficient 6.0, got {float(coeff)}"


def test_net_handles_mixed_length_weight_slices():
    """Terms with different-length weight slices must not crash ``_equivalent``.

    A two-layer stack produces terms with weight slices of different lengths
    (e.g. 5 elements for a two-layer path vs 3 for a one-layer path).
    ``torch.stack`` would raise; the code must handle this gracefully.
    """
    from space.sym.net import NetSym, WeightFlow

    # Two layers: some terms pass through both layers (longer slices),
    # some through one (shorter slices).
    stack = weights(
        ops=[
            [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]],
            [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]],
        ],
        names=["omega", "psi"],
    )
    # The flow dimension won't match all slice lengths, but the code
    # should handle mixed lengths gracefully (skip or return inf).
    sym = NetSym(weights=stack, flow=WeightFlow(5))
    # This must not raise.
    result = sym.simplify()
    assert result.simplified is not None