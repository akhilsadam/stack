"""``linear``: assume every dictionary operator composes linearly.

Linearity is what makes the whole stack one ``Add`` of terms, each a
coefficient times a nest of operators on an input field, so a layer's channels
merge with ``collect`` instead of a per-layer expansion: the sum over ``(i, t)``
is associative and commutative.  Redundant ops cancel two ways.

An op whose column is all zeros contributes nothing, so it drops out of the sum
on its own.  Two ops that differ only by an equivalent nest -- ``Lap`` after
``InvLap``, say -- collect into one coefficient, which is the basis shrinking
the app's equivalency rules describe.

The number is unchanged: the result is the same expression regrouped.
"""

import sympy as sp

from .base import Equation
from .base import Result
from .base import Sym

__all__ = ["LinearSym"]


class LinearSym(Sym):
    """Flatten the stack assuming linearity, then shrink the basis.

    This variant assumes every dictionary operator is linear -- which is why
    coefficients can be propagated out of operator nests and terms collected
    into a basis.  That is true of the current vocabulary: every operator is
    linear, so the flattening is a sum of ``coefficient * nest`` terms and
    the simplification is regrouping, not algebraic manipulation.

    The ``LINEAR`` declaration in the app's ``_sym.py`` records which
    operators this holds for; any operator not listed is still treated as
    linear by this variant (that is the variant's contract).  When a future
    vocabulary carries a non-linear token, the app should declare it in
    ``NONLINEAR`` and this variant will fall back to :class:`RewriteSym`'s
    behaviour rather than producing an incorrect result.
    """

    linear = True

    def simplify(self) -> Result:
        if not self.linear or self.nonlinearity:
            from .rewrite import RewriteSym
            return RewriteSym(
                weights=self.weights, names=self.names,
                rules=self.rules,
                linear=self.linearity, abelian=self.commutators,
                nonlinear=self.nonlinearity,
                threshold=self.threshold,
            ).simplify()
        expr = self.equation()
        shrunk = self.apply_rules(sp.expand(expr))
        simplified, dropped = self.cancel(shrunk)
        # merge the terms the rules left identical: same nest, one coefficient
        merged, _ = self.cancel(sp.expand(simplified), keep=True)
        return Result(expr=expr, simplified=sp.expand(merged), dropped=dropped)