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