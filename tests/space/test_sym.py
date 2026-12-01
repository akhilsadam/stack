import pytest
import torch

from space.plot.data import WeightStack
from space.sym import make_sym


def weights(ops, names, scales=None, offsets=None, readout=None, arities=None):
    """A ``WeightStack`` without a Stack: ops ``(L, C_out, C_in, terms)``."""
    return WeightStack(
        ops=torch.as_tensor(ops, dtype=torch.float64),
        scales=torch.as_tensor(scales, dtype=torch.float64) if scales is not None else torch.ones(len(ops), 2),
        offsets=torch.as_tensor(offsets, dtype=torch.float64) if offsets is not None else torch.zeros(len(ops), 2),
        readout=torch.as_tensor(readout, dtype=torch.float64) if readout is not None else torch.ones(1, 2),
        names=list(names),
        arities=tuple(arities) if arities is not None else (1,) * len(names),
        spatial=(),
    )


def app(**options):
    from apps.qg_apost_bkm._sym import app_sym

    return make_sym(**app_sym(**options))


def test_a_static_token_carries_its_sympy_object():
    """``make_static_token`` derives the object from the arity it declares.

    A token of arity 0 is an input field, so in an equation it stands alone as
    a symbol; any higher arity applies to the stack top, so it is a function
    there.  ``space/sym`` reads that back off the dictionary instead of the app
    restating it.
    """
    import sympy as sp

    from space.token import make_static_token

    field = make_static_token("omega", 0, lambda stack, **kw: kw.get("q", 0.0))
    operator = make_static_token("lap", 1, lambda stack, **kw: stack[-1])

    assert field.sympy == sp.Symbol("omega")
    assert field.sympy.is_Symbol
    assert operator.sympy == sp.Function("lap")
    assert operator.sympy.is_Function
    # the token's own arity is unchanged: the object is derived, not declared
    assert field.arity == 0 and operator.arity == 1


def test_equation_reports_the_stacks_terms():
    """Every dictionary token the weights touch appears by name."""
    stack = weights(
        ops=[[[[0.5, 0.25, 1.0], [0.5, 0.0, 0.0]], [[0.25, 0.5, 0.0], [0.5, 0.25, 0.5]]]],
        names=["omega", "psi", "lap"],
        arities=[0, 0, 1],
    )
    text = app(name="linear", weights=stack).simplify().equation()
    for term in ("omega", "psi", "lap"):
        assert term in text


def test_result_renders_the_equation_as_latex():
    """The equation and its simplification render as LaTeX alongside str."""
    import sympy as sp

    stack = weights(
        ops=[[[[0.5, 0.25, 1.0], [0.5, 0.0, 0.0]], [[0.25, 0.5, 0.0], [0.5, 0.25, 0.5]]]],
        names=["omega", "psi", "lap"],
        arities=[0, 0, 1],
    )
    result = app(name="linear", weights=stack).simplify()
    # a symbol the app named renders as its LaTeX name, not a bare word
    assert r"\omega" in result.equation_latex()
    assert r"\psi" in result.equation_latex()
    # the two forms are the two renderings of the same expression
    assert result.equation_latex() == sp.latex(result.expr)
    assert result.simplified_latex() == sp.latex(result.simplified)


def test_result_renders_each_term_as_latex():
    """A term renders its coefficient and nest as one LaTeX string."""
    import sympy as sp

    stack = weights(
        ops=[[[[0.5, 0.25, 1.0], [0.5, 0.0, 0.0]], [[0.25, 0.5, 0.0], [0.5, 0.25, 0.5]]]],
        names=["omega", "psi", "lap"],
        arities=[0, 0, 1],
    )
    result = app(name="linear", weights=stack).simplify()
    terms, tex_terms = result.equation_terms(), result.equation_terms_latex()
    assert len(tex_terms) == len(terms)
    for term, tex in zip(terms, tex_terms):
        assert tex == sp.latex(term.coefficient * term.nest)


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
        arities=[0, 0, 1],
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
        arities=[0, 0, 1],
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
        arities=[0, 0, 1, 1],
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
        arities=[0, 0, 1],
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


def test_sym_reads_symbols_and_operators_off_the_vocabularys_arity():
    """A zero-arity name is an input field; a positive one is an operator.

    ``space/sym`` reads the same vocabulary the stack trained on, so the app
    should not have to restate which name is which.  Deriving it also fixes the
    render: an arity-0 name held in the operators prints as ``omega(1)``, a
    call on the constant, rather than the field it is.
    """
    import sympy as sp

    stack = weights(ops=[[[[0.5, 0.25, 1.0]]]], names=["omega", "psi", "lap"],
                      arities=[0, 0, 1])
    sym = app(name="linear", weights=stack)
    assert set(sym.symbols) == {"omega", "psi"}
    assert set(sym.operators) == {"lap"}
    text = sym.simplify().equation()
    assert "omega(1)" not in text          # the field is not called on 1
    assert sp.Symbol("omega") in sym.equation().free_symbols
    assert "lap(1)" in text or "lap(omega)" in text


def test_a_name_with_no_arity_falls_back_to_an_operator():
    """Without arities, every name is an operator -- the old behaviour.

    A stack built before the vocabulary reached ``sym`` carries none, and the
    flatten reads each name as an operator rather than guessing which is a
    field.
    """
    stack = WeightStack(
        ops=torch.as_tensor([[[[0.5, 0.25, 1.0], [0.5, 0.0, 0.0]]]], dtype=torch.float64),
        scales=torch.ones(1, 2, dtype=torch.float64),
        offsets=torch.zeros(1, 2, dtype=torch.float64),
        readout=torch.ones(2, 2, dtype=torch.float64),
        names=["omega", "psi", "lap"],
        spatial=(),
    )
    text = app(name="linear", weights=stack).simplify().equation()
    assert "omega(1)" in text


def test_registry_rejects_an_unknown_variant():
    stack = weights(ops=[[[[0.5, 0.5]]]], names=["omega"])
    with pytest.raises(ValueError):
        app(name="nope", weights=stack)

def test_terms_puts_the_coefficient_and_the_nest_in_the_right_fields():
    """A term's fields hold what their names say, in both notations.

    The reverse -- the nest inside ``coefficient`` -- squares the operand when
    the two are multiplied back together, so a written ``1.75*omega`` reads as
    ``1.75*omega**2``.
    """
    import sympy as sp

    stack = weights(
        ops=[[[[0.5, 0.25, 1.0], [0.5, 0.0, 0.0]], [[0.25, 0.5, 0.0], [0.5, 0.25, 0.5]]]],
        names=["omega", "psi", "lap"],
        arities=[0, 0, 1],
    )
    result = app(name="linear", weights=stack).simplify()
    by_nest = {str(t.nest): t for t in result.equation_terms()}
    term = by_nest["omega"]
    # the coefficient is the number, the nest is what it multiplies
    assert float(term.coefficient) == 1.75
    assert term.nest == sp.Symbol("omega")
    assert str(term) == "1.75*omega"
