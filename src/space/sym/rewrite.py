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