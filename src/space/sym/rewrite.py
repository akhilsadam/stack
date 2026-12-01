"""``rewrite``: the operators are not assumed linear.

Same flattening and the same rule pairs as :mod:`space.sym.linear`, but
without the associativity that lets terms collect into a basis: a non-linear
token keeps its operands in order, so the simplification is the rule pairs
themselves plus the like-term collection sympy gives us for free.

This is the variant an app uses once its vocabulary carries a non-linear token
(``square``, ``jacobian``, ...): the app declares the rewrites, and this class
applies them.
"""

import sympy as sp

from .base import Equation
from .base import Result
from .base import Sym

__all__ = ["RewriteSym"]


class RewriteSym(Sym):
    """Apply the app's rewrites without assuming operator linearity."""

    linear = False

    def simplify(self) -> Result:
        expr = self.equation()
        shrunk = self.apply_rules(expr)
        simplified, dropped = self.cancel_each(shrunk)
        return Result(expr=expr, simplified=sp.expand(simplified), dropped=dropped)

    def cancel_each(self, expr):
        """Threshold each summand, as the linear variant does.

        The equation's terms stay terms of a non-linear expression, so the
        expansion must not chase a rewritten form the rules did not ask for.
        """
        expanded = sp.expand(expr)
        if expanded == expr or not self.threshold:
            return expr, ()
        from .base import Equation as _Equation

        kept, dropped = [], []
        for term in expanded.as_ordered_terms():
            coefficient, nest = term.as_coeff_Mul()
            (kept if abs(float(coefficient)) > self.threshold else dropped).append(
                _Equation(coefficient, nest)
            )
        return sp.Add(*[t.coefficient * t.nest for t in kept]), tuple(dropped)