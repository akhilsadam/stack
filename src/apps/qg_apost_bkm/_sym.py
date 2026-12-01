"""The QG app's symbols and rules for ``space/sym``.

Tiny and organized on purpose: one symbol per dictionary input, one operator per
dictionary operator, and one list of ``(pattern, replacement)`` sympy rule
pairs.  ``space/sym`` knows nothing about QG -- it reads what this module
returns.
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

SYMBOLS = [omega, psi]

# the active vocabulary; ``invlap`` is commented out of ``build_vocab``, so it
# is here for when the equivalent rule is wanted, not because a token exists.
DEFAULT_NAMES = ["omega", "psi", "lap", "invlap"]

RULES = {
    "linear": linear_rules,
    "rewrite": rewrite_rules,
}


def app_sym(weights=None, name="linear", rules=None, names=None, **options):
    """The sym options this app supplies.

    ``rules`` names a rule list from :data:`RULES` or is that list itself;
    ``names`` overrides the dictionary, defaulting to the active vocabulary.
    Everything the caller passes through -- the weight bundle, a threshold --
    is forwarded unchanged.
    """
    return {
        "name": name,
        "symbols": SYMBOLS,
        "rules": rules if isinstance(rules, (list, tuple)) else RULES.get(rules or name, ()),
        "names": list(names) if names else DEFAULT_NAMES,
        "weights": weights,
        **options,
    }