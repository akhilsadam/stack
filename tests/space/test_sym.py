import pytest
import torch

from space.plot.data import WeightStack
from space.sym import make_sym


def weights(ops, names, scales=None, offsets=None, readout=None):
    """A ``WeightStack`` without a Stack: ops ``(L, C_out, C_in, terms)``."""
    return WeightStack(
        ops=torch.as_tensor(ops, dtype=torch.float64),
        scales=torch.as_tensor(scales, dtype=torch.float64) if scales is not None else torch.ones(len(ops), 2),
        offsets=torch.as_tensor(offsets, dtype=torch.float64) if offsets is not None else torch.zeros(len(ops), 2),
        readout=torch.as_tensor(readout, dtype=torch.float64) if readout is not None else torch.ones(1, 2),
        names=list(names),
        spatial=(),
    )


def app(**options):
    from apps.qg_apost_bkm._sym import app_sym

    return make_sym(**app_sym(**options))


def test_equation_reports_the_stacks_terms():
    """Every dictionary token the weights touch appears by name."""
    stack = weights(
        ops=[[[[0.5, 0.25, 1.0], [0.5, 0.0, 0.0]], [[0.25, 0.5, 0.0], [0.5, 0.25, 0.5]]]],
        names=["omega", "psi", "lap"],
    )
    text = app(name="linear", weights=stack).simplify().equation()
    for term in ("omega", "psi", "lap"):
        assert term in text


def test_equation_carries_every_layers_weights():
    """A deeper layer's coefficient reaches the top term, not just the last."""
    import sympy as sp

    # layer 0 puts ``2*omega`` on channel 0; layer 1 reads channel 0 through
    # ``lap`` with weight 5, so the top term carries both, ``5 * 2 = 10``
    stack = weights(
        ops=[
            [[[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]]],
            [[[0.0, 0.0, 5.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        ],
        names=["omega", "psi", "lap"],
    )
    coefficients = dict(
        (str(t.as_coeff_Mul()[1]), float(t.as_coeff_Mul()[0]))
        for t in sp.expand(app(name="linear", weights=stack).equation())
        .as_ordered_terms()
    )
    assert coefficients.get("lap(omega)") == 10.0
    # each term records the weights it came through, in stack order
    recorded = [t for t in app(name="linear", weights=stack).flatten()
                if str(t[1]) == "lap(omega)"]
    assert recorded[0][2] == (2.0, 1.0, 5.0, 1.0, 1.0)


def test_linear_cancels_an_operator_that_learned_nothing():
    stack = weights(
        ops=[[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
        names=["omega", "psi", "lap"],
    )
    result = app(name="linear", weights=stack).simplify()
    assert result.cancelled() == 1
    assert "omega" not in result.simplified_equation()


def test_linear_merges_equivalent_nests():
    """``Lap`` after ``InvLap`` is the identity, so those two terms are one."""
    stack = weights(
        ops=[
            [[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
            [[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
        ],
        names=["omega", "psi", "lap", "invlap"],
        offsets=[[0.0, 0.0], [0.0, 2.0]],
    )
    result = app(name="linear", weights=stack).simplify()
    assert len(result.simplified_terms()) < len(result.equation_terms())
    assert "Lap" not in result.simplified_equation()


def test_rewrite_leaves_the_value_untouched():
    import sympy as sp

    stack = weights(
        ops=[[[[0.5, 0.25, 1.0], [0.25, 0.5, 0.0]], [[0.5, 0.0, 0.0], [0.25, 0.5, 1.0]]]],
        names=["omega", "psi", "lap"],
    )
    sym = app(name="rewrite", weights=stack)
    expr = sym.equation()
    rewritten = sym.apply_rules(expr)
    assert sp.simplify(rewritten - expr) == 0


def test_threshold_cancellation_is_numerically_guarded():
    """The simplification preserves the value up to what was discarded."""
    stack = weights(
        ops=[[[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[1e-12, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
        names=["omega", "psi", "lap"],
        offsets=[[1e-12, 0.0]],
    )
    result = app(name="linear", weights=stack, threshold=1e-6).simplify()
    assert result.cancelled() == 1
    assert result.residual() < 1e-6


def test_registry_selects_the_variant_by_name():
    from space.sym.linear import LinearSym

    stack = weights(ops=[[[[0.5, 0.5]]]], names=["omega"])
    assert isinstance(app(name="linear", weights=stack), LinearSym)


def test_registry_rejects_an_unknown_variant():
    stack = weights(ops=[[[[0.5, 0.5]]]], names=["omega"])
    with pytest.raises(ValueError):
        app(name="nope", weights=stack)