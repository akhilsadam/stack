import sympy as sp

def rules(ctx):
    _w = sp.Wild("w")
    out = []
    out.append((ctx.lap(ctx.invlap(_w)), _w))
    out.append((ctx.invlap(ctx.lap(_w)), _w))
    out.append((ctx.lap(ctx.psi), ctx.omega))
    
    return out


# every operator in the current vocabulary is linear, which is why the
# stack's coefficients can be propagated out of operator nests and the whole
# expression flattens into one ``Add`` of ``coefficient * nest`` terms.  The
# scaling homomorphism and the additive distribution are derived from this
# declaration rather than written out as pattern pairs.  A token the
# vocabulary adds later arrives with its own arity and needs a line here only
# when it is not linear -- declare it in ``NONLINEAR`` instead.
LINEAR = ("lap", "invlap")
# declare non-linear tokens here when the vocabulary gains them; ``LinearSym``
# will fall back to ``RewriteSym`` so no incorrect collection happens
NONLINEAR = ()
# every pair in this dictionary commutes; a pair left out keeps its order,
# which is what stops a rule from swapping operators that do not commute
ABELIAN = ()