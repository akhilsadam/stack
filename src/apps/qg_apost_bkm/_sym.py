"""The QG app's symbols and rules for ``space/sym``.

The dictionary input fields and the operators are read straight off the
vocabulary by ``space/sym`` -- the same ``build_vocab`` tokens the stack trained
on, by their arity -- so they are not restated here.  What is left is what no
vocabulary can tell an equation simplifier: the rule pairs that hold for this
app's operators.
"""

import sympy as sp

omega, psi = sp.symbols("omega psi")
# the operator functions carry the dictionary's own names, so a rule's pattern
# matches the nest the equation builds from ``build_vocab``'s tokens
lap = sp.Function("lap")
invlap = sp.Function("invlap")

_w = sp.Wild("w")

# equivalences that hold for linear operators: the Laplacian inverted by the
# inverse Laplacian is the identity, and inverting that again is the same.
linear_rules = [
    (lap(invlap(_w)), _w),
    (invlap(lap(_w)), _w),
    (lap(lap(_w)), lap(_w)),
]

# rewrites a non-linear dictionary may need.  Empty until the vocabulary
# carries a non-linear token; the shape is here for when it does.
rewrite_rules = []

RULES = {
    "linear": linear_rules,
    "rewrite": rewrite_rules,
}


def app_sym(weights=None, name="linear", rules=None, **options):
    """The sym options this app supplies.

    Only the rules travel: the names, and therefore which name is a symbol and
    which is an operator, are read from the weights' own vocabulary.  ``rules``
    names a rule list from :data:`RULES` or is that list itself.  Everything the
    caller passes through -- the weight bundle, a threshold -- is forwarded
    unchanged.
    """
    return {
        "name": name,
        "rules": rules if isinstance(rules, (list, tuple)) else RULES.get(rules or name, ()),
        "weights": weights,
        **options,
    }